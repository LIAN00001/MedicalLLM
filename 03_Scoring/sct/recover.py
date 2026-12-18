from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import json
import re
import sys
import unicodedata
HEADER = re.compile('(?im)#{1,6}\\s*scenario\\b|(?im)^\\s*\\*{0,2}scenario\\*{0,2}\\b|(?i)\\*\\*scenario\\*\\*')
RATING = re.compile('(?i)\\b(?:rating|answer)\\s*[:：=]\\s*([+\\-−]?[012])(?!\\d)')
SPEAKER = re.compile('(?i)(?:^|\\s)(?:assistant|user)\\s*[:：]?\\s+')
STOP = set('\na an the patient patients and or of to in for with from\nis was were are be been this that these those which\nif you thinking considering diagnosis hypothesis ordering\ntesting performing prescribing recommending information\nadditional then find finding found new history scenario\nlikelihood would should could might case clinical\nmale female year old years presents presented\nhis her she he has had have their about through\n'.split())

def words(value):
    value = unicodedata.normalize('NFKC', str(value or '')).casefold()
    return {x for x in re.findall('[a-z0-9]+', value) if len(x) >= 3 and x not in STOP}

def core(value):
    return str(value or '').split(':', 1)[-1]

def recover(response, ref):
    heading = HEADER.search(response)
    if heading is None:
        return (None, 'NO_SCENARIO_BOUNDARY', {})
    prefix = response[:heading.start()]
    labels = list(RATING.finditer(prefix))
    if not labels:
        return (None, 'NO_OPENING_RATING', {})
    first = labels[0]
    if first.start() > 160:
        return (None, 'RATING_NOT_AT_OPENING', {})
    before = prefix[:first.start()].casefold()
    if any((x in before for x in ('please respond with', 'please provide', 'following format', 'example 1', 'scenario 1'))):
        return (None, 'INSTRUCTION_OR_EXAMPLE', {})
    values = {int(m.group(1).replace('−', '-')) for m in labels}
    if len(values) != 1:
        return (None, 'OPENING_RATING_CONFLICT', {})
    value = next(iter(values))
    body = prefix[first.end():]
    next_rating = RATING.search(body)
    if next_rating:
        body = body[:next_rating.start()]
    speaker = SPEAKER.search(body)
    if speaker:
        body = body[:speaker.start()]
    body = body.strip()
    if len(body) < 65 or len(words(body)) < 7:
        return (None, 'OPENING_EXPLANATION_TOO_SHORT', {})
    body_words = words(body)
    hypothesis = words(core(ref['question']))
    additional = words(core(ref['additional_info']))
    stem = words(ref['sct_stem'])
    h = sorted(hypothesis & body_words)
    a = sorted(additional & body_words)
    s = sorted(stem & body_words)
    evidence = {'hypothesis_hits': h[:10], 'additional_hits': a[:10], 'stem_hits': s[:10], 'opening_length': len(body)}
    if h and (a or len(s) >= 2):
        return (value, 'TARGET_PREFIX_STRONG', evidence)
    distinctive_h = [term for term in h if len(term) >= 3 and HYPOTHESIS_DF.get(term, 0) <= 2]
    if distinctive_h and len(body) >= 100 and (len(labels) == 1):
        evidence['distinctive_hypothesis_hits'] = distinctive_h[:10]
        return (value, 'TARGET_PREFIX_DISTINCTIVE_HYPOTHESIS', evidence)
    if len(a) >= 2 and len(s) >= 2:
        return (value, 'TARGET_PREFIX_ADDITIONAL', evidence)
    if h or (a and s):
        return (None, 'POTENTIAL_TARGET_PREFIX', evidence)
    return (None, 'PREFIX_TARGET_NOT_ESTABLISHED', evidence)
