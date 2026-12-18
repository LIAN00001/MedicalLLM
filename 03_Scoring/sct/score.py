from pathlib import Path
from collections import Counter, defaultdict
import ast
import csv
import hashlib
import json
import re
import sys

def rating_valid(value):
    return value is None or (type(value) is int and -2 <= value <= 2)

def credit(rating, votes):
    if rating is None:
        return 0.0
    return votes[rating] / max(votes.values())
