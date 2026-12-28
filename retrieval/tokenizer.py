import json, re
from pathlib import Path
english_stopwords = frozenset(json.loads(Path(__file__).with_name("english.json").read_text()))
corpus_stopwords = ["category", "references", "also", "external", "links",
                    "may", "first", "see", "history", "people", "one", "two",
                    "part", "thumb", "including", "second", "following",
                    "many", "however", "would", "became"]

all_stopwords = english_stopwords.union(corpus_stopwords)
RE_WORD = re.compile(r"""[\#\@\w](['\-]?\w){2,24}""", re.UNICODE)

def tokens(text):
    for match in RE_WORD.finditer((text or '').lower()):
        term = match.group()
        if term not in all_stopwords:
            yield term
