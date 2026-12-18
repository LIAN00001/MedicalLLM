import csv
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
RATING = re.compile('(?i)\\b(?:final\\s+)?(?:rating|answer|AI)\\s*[:：=]\\s*([+\\-−]?[012])(?![\\d\\w])')
LEAD = re.compile('\\A\\s*([+\\-−]?[012])(?=$|[\\s.,:;()\\-])')
FIRST_RATING = re.compile('(?i)\\A\\s*(?:final\\s+)?(?:rating|answer)\\s*[:：=]\\s*([+\\-−]?[012])(?!\\d)')
SCENARIO = re.compile('(?im)^[ \\t]*(?:#{1,6}[ \\t]*)?scenario(?:[ \\t]+(?:\\d+|[A-Z]))?\\b|[ \\t]+#{2,6}[ \\t]*scenario\\b')
FORMAL = re.compile('(?is)<parameter\\s*=\\s*response_type\\s*>\\s*final\\s*</parameter>')
THINK_END = re.compile('(?i)</think\\s*>')
INSTRUCTION = re.compile('(?i)^\\s*please\\s+(?:provide|respond)|provide your answer with the following format')
CORRECT = re.compile('(?i)\\b(?:i (?:need to )?(?:revise|correct)|let me reconsider|actually|correction|corrected|final answer|final rating|change my answer|instead)\\b')

def norm(value):
    value = unicodedata.normalize('NFKC', str(value or '')).lower()
    return ' '.join(re.findall('[a-z0-9]+', value))

def core(value):
    return str(value or '').split(':', 1)[-1]

def relevant(text, stem, hyp, additional):
    t = norm(text)
    terms = [norm(core(hyp)), norm(core(additional)), norm(stem)[:75].rstrip()]
    weights = [4, 4, 2]
    return sum((weight for (term, weight) in zip(terms, weights) if len(term) >= 8 and term in t))

def matches(text):
    return [(m.start(), m.end(), int(m[1].replace('−', '-'))) for m in RATING.finditer(text)]

def choose(text, allow_lead=False):
    found = matches(text)
    lead = LEAD.match(text) if allow_lead else None
    leading = int(lead[1].replace('−', '-')) if lead else None
    if not found:
        if lead:
            return (leading, 'BARE_NUMBER')
        return (None, 'NO_RATING')
    vals = {x[2] for x in found}
    if len(vals) == 1:
        val = found[0][2]
        if leading is not None and leading != val:
            return (None, 'LEADING_CONFLICT')
        return (val, 'UNIQUE_LABEL')
    finals = list(re.finditer('(?i)\\bfinal\\s+(?:rating|answer)\\s*[:：=]\\s*([+\\-−]?[012])(?!\\d)', text))
    if finals:
        final_vals = {int(m[1].replace('−', '-')) for m in finals}
        if len(final_vals) == 1:
            return (int(finals[-1][1].replace('−', '-')), 'FINAL_LABEL')
    middle = text[found[0][1]:found[-1][0]]
    if CORRECT.search(middle):
        return (found[-1][2], 'CORRECTED_LABEL')
    return (None, 'CONFLICT')

def split_blocks(text):
    headers = list(SCENARIO.finditer(text))
    if not headers:
        return (text, [])
    prefix = text[:headers[0].start()]
    pieces = []
    for (i, m) in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        segment = text[m.start():end]
        number = re.search('(?i)\\bscenario\\s*(\\d+)\\b', segment[:70])
        pieces.append((int(number[1]) if number else None, segment))
    return (prefix, pieces)

def parse(response, stem, hyp, additional):
    text = str(response or '').strip()
    if not text:
        return (None, 'EMPTY')
    if re.search('(?is)<think\\b[^>]*>', text) and (not THINK_END.search(text)):
        return (None, 'UNFINISHED_THINK')
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            vals = [int(str(obj[k]).strip()) for k in ('final_rating', 'rating', 'answer') if k in obj and re.fullmatch('[+\\-−]?[012]', str(obj[k]).strip())]
            if vals and len(set(vals)) == 1:
                return (vals[0], 'JSON')
    except (ValueError, TypeError):
        pass
    for (kind, pattern) in (('FORMAL_FINAL', FORMAL), ('AFTER_THINK', THINK_END)):
        marks = list(pattern.finditer(text))
        if not marks:
            continue
        tail = text[marks[-1].end():]
        (val, why) = choose(tail)
        if val is None:
            continue
        (_, tail_blocks) = split_blocks(tail)
        if tail_blocks and (not any((relevant(block, stem, hyp, additional) >= 4 for (_, block) in tail_blocks))):
            return (None, kind + '_OFFTARGET')
        return (val, kind + '_' + why)
    (prefix, blocks) = split_blocks(text)
    n = LEAD.match(prefix)
    initial_num = int(n[1].replace('−', '-')) if n else None
    r = FIRST_RATING.match(prefix)
    initial_rating = int(r[1].replace('−', '-')) if r else None
    after_number = prefix[n.end():] if n else ''
    explained = bool(n and re.match('(?is)^\\s*(?:[.,:;\\-]\\s*)?(?:explanation|reasoning|because|the patient|the presence|this|in this case|\\()', after_number))
    instruction = bool(n and INSTRUCTION.search(after_number[:170]))
    if instruction:
        (val, why) = choose(text[n.end():])
        return (val, 'INSTRUCTION_' + why)
    if explained and initial_num is not None:
        return (initial_num, 'LEADING_EXPLAINED_FIRST')
    if blocks:
        numbers = [number for (number, _) in blocks if number is not None]
        if numbers[:5] == [1, 2, 3, 4, 5] and 6 in numbers:
            target = next((block for (number, block) in blocks if number == 6))
            (val, why) = choose(target)
            return (val, 'SIXTH_' + why)
        ranked = [(relevant(block, stem, hyp, additional), block) for (_, block) in blocks]
        highest = max((score for (score, _) in ranked))
        candidates = [block for (score, block) in ranked if score == highest] if highest >= 4 else []
        if candidates:
            found = [choose(block)[0] for block in candidates]
            if all((v is not None for v in found)) and len(set(found)) == 1:
                if initial_rating is not None and (not prefix[r.end():].strip()) and (initial_rating != found[0]):
                    return (None, 'OPENING_TARGET_CONFLICT')
                return (found[0], 'MATCHED_SCENARIO')
            if len(candidates) == 1 and initial_rating is not None and (not prefix[r.end():].strip()) and (found[0] is None):
                return (initial_rating, 'OPENING_TARGET_SCENARIO')
            return (None, 'TARGET_AMBIGUOUS')
        if initial_rating is not None and relevant(prefix[r.end():], stem, hyp, additional) >= 4:
            return (initial_rating, 'OPENING_TARGET_EXPLANATION')
        return (None, 'OTHER_SCENARIOS')
    if initial_rating is not None:
        if len(matches(text)) == 1:
            return (initial_rating, 'DIRECT_LABEL')
        (val, why) = choose(text)
        if val is not None:
            return (val, 'DIRECT_' + why)
        return (None, 'MULTI_DIRECT_CONFLICT')
    found = matches(text)
    if len(found) > 1:
        target_values = []
        for (i, (_, end, value)) in enumerate(found):
            stop = found[i + 1][0] if i + 1 < len(found) else len(text)
            if relevant(text[end:stop], stem, hyp, additional) >= 4:
                target_values.append(value)
        if target_values:
            if len(set(target_values)) == 1:
                return (target_values[0], 'TARGET_RATING_FRAGMENT')
            return (None, 'MULTIPLE_TARGET_RATINGS')
    (val, why) = choose(text, allow_lead=True)
    if val is not None:
        return (val, 'GENERAL_' + why)
    return (None, 'UNRESOLVED_' + why)
