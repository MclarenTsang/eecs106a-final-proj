"""What a sentence asks for, and which YOLO label a spoken name means. Pure Python.

    parse("Eve, go to the water bottle")  -> Command('go', 'water bottle')
    parse("what do you see?")                -> Command('list')       (with require_wake=False)
    match_label('mug', ['cup', 'bottle'])    -> 'cup'

Commands that move the robot need the wake word ("Eve", see WAKE_WORDS) unless it is
turned off, so talk in the room doesn't send it anywhere. "Stop" never needs it.
"""
import difflib
import re
from dataclasses import dataclass

# The 80 COCO classes YOLOv8n knows (perception_node's yolo_model). object_goal_node matches
# these names exactly, so a goal is only ever one of them.
COCO = (
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
    'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
    'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle',
    'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
    'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant',
    'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors',
    'teddy bear', 'hair drier', 'toothbrush',
)

# What people say -> the COCO class. Checked after an exact match.
SYNONYMS = {
    'mug': 'cup', 'coffee cup': 'cup', 'glass': 'cup', 'water bottle': 'bottle',
    'phone': 'cell phone', 'cellphone': 'cell phone', 'mobile phone': 'cell phone',
    'smartphone': 'cell phone', 'iphone': 'cell phone', 'computer': 'laptop',
    'notebook': 'laptop', 'macbook': 'laptop', 'television': 'tv', 'monitor': 'tv',
    'sofa': 'couch', 'ball': 'sports ball', 'football': 'sports ball', 'soccer ball': 'sports ball',
    'basketball': 'sports ball', 'tennis ball': 'sports ball', 'plant': 'potted plant',
    'flower pot': 'potted plant', 'table': 'dining table', 'desk': 'dining table',
    'bag': 'backpack', 'purse': 'handbag', 'teddy': 'teddy bear', 'stuffed animal': 'teddy bear',
    'bike': 'bicycle', 'doughnut': 'donut', 'hairdryer': 'hair drier', 'hair dryer': 'hair drier',
    'fridge': 'refrigerator', 'people': 'person', 'man': 'person', 'woman': 'person',
    'kid': 'person', 'controller': 'remote', 'tv remote': 'remote', 'wineglass': 'wine glass',
}

WAKE_WORDS = ('hey eve', 'ok eve', 'okay eve', 'hello eve', 'hi eve', 'eve', 'eva',
              'hey reachy', 'ok reachy', 'okay reachy', 'hello reachy', 'hi reachy', 'reachy',
              'reachie', 'richie')

FILLER = re.compile(r"\b(please|can you|could you|would you|will you|now|for me|thanks|thank you|"
                    r"right away|okay|ok|um+|uh+|so)\b")
ARTICLE = re.compile(r'^(the|a|an|that|this|my|our|some)\s+')

GO = re.compile(r'\b(?:go|drive|move|head|navigate|get|run|roll|take (?:me|us|it|yourself)|'
                r'bring (?:me|us)|find|fetch|look for|search for|seek)\b(?:\s+(?:over|back))?'
                r'(?:\s+(?:to|towards?|toward|for|at|near|next to|up to))?\s+(?P<target>.+)$')
LIST = re.compile(r'\b(what (?:do|can) you see|what(?:\'s| is| are)? (?:there|around|in the room|on '
                  r'the (?:field|floor|map))|what objects|which objects|list (?:(?:the|all|every|of)\s+)*'
                  r'(?:objects|things|items)|(?:tell|show) me what you see|what have you (?:seen|found)|'
                  r'anything (?:there|around)|what do you notice|look around)\b')
WHERE = re.compile(r'\b(?:where(?:\'s| is| are)|which way is|where can i find)\s+(?P<target>.+)$')
# WALL-E's battery: "how's the battery", "battery level", "is WALL-E charged".
BATTERY = re.compile(r'\b(battery|batteries|charge level|is (?:wall ?e|the robot) charged|how much charge)\b')
# Say the last reply again. For someone who can't see the field map, or missed it.
REPEAT = re.compile(r'\b(say (?:that|it) again|repeat (?:that|it|yourself)|repeat|what did you say|'
                    r'come again|pardon|one more time)\b')
STATUS = re.compile(r'\b(status|how(?:\'s| is) it going|are (?:you|we) there(?: yet)?|did you '
                    r'(?:make it|get there|arrive)|what are you doing|progress)\b')
# Ways to say stop that someone who doesn't know the commands tries first (docs/demos.md).
STOP = re.compile(r'\b(stop|halt|freeze|cancel|abort|stay|never ?mind|hold on|don\'t move|give up|'
                  r'forget (?:it|about it)|quit|that\'s enough|enough)\b')
HELP = re.compile(r'\b(help|what can you do|what can i say|commands?|options)\b')
# A short answer to "Do you want to hear what I can do?". Needs no wake word, only right after.
YES = re.compile(r'^(?:yes|yeah|yep|yup|sure|ok(?:ay)?|please|yes please|go ahead)\b')
NO = re.compile(r'^(?:no|nope|nah|no thanks|never mind)\b')
# Speaker volume: "louder", "quieter", "volume 50", "volume up", "full volume". Checked first.
VOLUME_SET = re.compile(r'\b(?:volume|loudness)\s+(?:to\s+|at\s+)?(?P<n>\d{1,3})\b|\b(?P<n2>\d{1,3})\s*(?:percent|%)?\s+volume\b')
VOLUME_UP = re.compile(r'\b(louder|speak up|turn (?:it |yourself |the volume )?up|volume up|more volume)\b')
VOLUME_DOWN = re.compile(r'\b(quieter|softer|too loud|turn (?:it |yourself |the volume )?down|volume down|less volume)\b')
VOLUME_MAX = re.compile(r'\b(full volume|max(?:imum)? volume|volume max(?:imum)?)\b')
VOLUME_ASK = re.compile(r'\b(what(?:\'s| is) (?:the |your )?volume|how loud are you)\b')

# Every object with how sure YOLO is, most sure first. Checked before LIST.
LIST_ALL = re.compile(r'\b(list (?:it )?(?:all|off|of all)|list everything|list (?:(?:the|all|every)\s+)*(?:objects|things|'
                      r'items) (?:by|with) confidence|how (?:sure|confident) are you|confidence)\b')


@dataclass(frozen=True)
class Command:
    kind: str
    target: str = ''            # the spoken object name, for 'go' and 'where'; for 'volume':
                                # 'up', 'down', 'ask' or the level as digits
    text: str = ''              # the cleaned sentence


def normalise(text):
    """Lower case, no punctuation, single spaces."""
    text = re.sub(r"[^a-z0-9' ]+", ' ', str(text).lower().replace("’", "'").replace('-', ' '))
    return re.sub(r'\s+', ' ', text).strip()


def strip_wake(text):
    """(text without a leading wake word, whether there was one)."""
    for word in WAKE_WORDS:
        if text == word:
            return '', True
        if text.startswith(word + ' '):
            return text[len(word) + 1:], True
    return text, False


def clean_target(text):
    text = FILLER.sub(' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'\b(please|now|again|there)$', '', text).strip()
    while True:
        stripped = ARTICLE.sub('', text)
        if stripped == text:
            return text
        text = stripped


def parse(text, require_wake=True):
    """What `text` (one transcribed sentence) asks for."""
    words = normalise(text)
    words, woke = strip_wake(words)
    if not words:
        return Command('none' if not woke else 'help', text=words)
    # Stop first, and without the wake word: it must always work.
    if STOP.search(words.replace('stop sign', '')) or re.search(
            r"\b(?:do not|don't|dont|never) (?:go|drive|move|head|navigate|come back)\b", words):
        return Command('stop', text=words)
    if require_wake and not woke:
        return Command('none', text=words)
    if BATTERY.search(words):
        return Command('battery', text=words)
    if REPEAT.search(words):
        return Command('repeat', text=words)
    m = VOLUME_SET.search(words)
    if m:
        return Command('volume', m.group('n') or m.group('n2'), words)
    if VOLUME_MAX.search(words):
        return Command('volume', '100', words)
    if VOLUME_UP.search(words):
        return Command('volume', 'up', words)
    if VOLUME_DOWN.search(words):
        return Command('volume', 'down', words)
    if VOLUME_ASK.search(words):
        return Command('volume', 'ask', words)
    if re.fullmatch(r'(?:thank you|thanks)(?: so much| a lot)?(?: eve)?', words):
        return Command('thanks', text=words)
    plain = clean_target(words)
    if plain in ('introduce yourself', 'who are you', "what's your name", 'what is your name'):
        return Command('intro', text=words)
    if plain in ('come back', 'go home', 'return home', 'return to the start', 'go back to the start'):
        return Command('home', text=words)
    if re.fullmatch(r"(?:what(?:'s| is)|which object is) (?:the )?(?:closest|nearest)(?: object)?"
                    r"(?: to (?:you|the robot|the turtlebot))?", plain):
        return Command('closest', text=words)
    count = re.search(r'\bhow many (.+?)(?: (?:do you see|can you see|are there))?'
                      r'(?: please)?$', words)
    if count:
        return Command('count', clean_target(count.group(1)), words)
    if HELP.search(words):
        return Command('help', text=words)
    if LIST_ALL.search(words) and not re.search(r'\blist all (?:the )?(?:objects|things|items)$', words):
        return Command('list_all', text=words)
    if LIST.search(words):
        return Command('list', text=words)
    if STATUS.search(words):
        return Command('status', text=words)
    m = WHERE.search(words)
    if m:
        return Command('where', clean_target(m.group('target')), words)
    m = GO.search(words)
    if m and clean_target(m.group('target')):
        target = clean_target(m.group('target'))
        if target.startswith(('nearest ', 'closest ')):
            return Command('nearest', target.split(' ', 1)[1], words)
        return Command('go', target, words)
    return Command('unknown', text=words)


def _singular(word):
    if word.endswith('ies') and len(word) > 4:
        return word[:-3] + 'y'
    if word.endswith(('ches', 'shes', 'sses', 'xes')):
        return word[:-2]
    if word.endswith('s') and not word.endswith('ss') and len(word) > 3:
        return word[:-1]
    return word


def match_label(spoken, labels=(), known=COCO):
    """The label `spoken` means: one of `labels` (what is on the map now) if it can be, else a
    known class, else None. Tries exact, synonym, singular, then a close spelling."""
    spoken = clean_target(normalise(spoken))
    if not spoken:
        return None
    labels = [str(label).lower() for label in labels]
    candidates = list(dict.fromkeys(labels + list(known)))
    singular = ' '.join(_singular(w) for w in spoken.split())
    tries = [spoken, singular, SYNONYMS.get(spoken), SYNONYMS.get(singular)]
    # "the red water bottle": try the last one and two words too
    words = singular.split()
    for n in (2, 1):
        if len(words) > n:
            tail = ' '.join(words[-n:])
            tries += [tail, SYNONYMS.get(tail)]
    for name in tries:
        if name and name in labels:
            return name
    for name in tries:
        if name and name in candidates:
            return name
    close = difflib.get_close_matches(singular, candidates, n=1, cutoff=0.75)
    return close[0] if close else None


NUMBERS = ('no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten')


def _plural(label):
    if label == 'person':
        return 'people'
    if label.endswith(('s', 'sh', 'ch', 'x')):
        return label + 'es'
    if label.endswith('y') and label[-2:-1] not in 'aeiou':
        return label[:-1] + 'ies'
    return label + 's'


def article(label):
    return 'an' if label[0] in 'aeiou' else 'a'


def count_phrase(label, n):
    if n == 1:
        return f'{article(label)} {label}'
    return f'{NUMBERS[n] if n < len(NUMBERS) else n} {_plural(label)}'


def join_words(items):
    items = list(items)
    if len(items) <= 1:
        return ''.join(items)
    return ', '.join(items[:-1]) + ' and ' + items[-1]


def list_reply(labels):
    """'I see two cups, a bottle and a laptop.' from the labels on the map (repeats counted)."""
    counts = {}
    for label in labels:
        counts[str(label).lower()] = counts.get(str(label).lower(), 0) + 1
    if not counts:
        return "I don't see any objects right now."
    ordered = sorted(counts, key=lambda k: (-counts[k], k))
    return 'I see ' + join_words(count_phrase(k, counts[k]) for k in ordered) + '.'


def list_all_reply(objects, most=8):
    """'Most sure first: a bottle, 86 percent; a couch, 74 percent.' Every object on the map,
    one by one, from YOLO's highest confidence to its lowest. At most `most` of them."""
    found = []
    for o in objects:
        label = str(o.get('label', '')).lower()
        try:
            confidence = float(o.get('confidence'))
        except (TypeError, ValueError):
            continue
        if label and confidence == confidence:
            found.append((confidence, label))
    if not found:
        return "I don't see any objects right now."
    found.sort(key=lambda c: (-c[0], c[1]))
    said = [f'{article(label)} {label}, {round(100 * c)} percent' for c, label in found[:most]]
    more = f' And {len(found) - most} more.' if len(found) > most else ''
    first = 'Most sure first: ' if len(found) > 1 else 'I see '
    return first + '; '.join(said) + '.' + more


OFFER_HELP = "Sorry, I didn't catch that. Do you want to hear what I can do?"
# Short on purpose: the six things someone who knows nothing needs (docs/demos.md, the blind
# test). Everything else works when said but isn't read out here.
HELP_REPLY = ('You can say: Eve, what do you see? Eve, go to the bottle. Eve, where is the bottle? '
              'Eve, what are you doing? Or just: stop. Say help to hear this again.')
