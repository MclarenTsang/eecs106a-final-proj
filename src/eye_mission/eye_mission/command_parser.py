"""Extract a single object description from a spoken command."""
import re

_OPEN_COMMAND = re.compile(
    r'(?:(?:hey\s+)?(?:reachy|ricci|richie)[,\s]+)?(?:please[,\s]+)?'
    r'(?:(?:can|could|would) you\s+)?(?:please\s+)?'
    r'(?:find|go to|head to|take me to)\s+(?:(?:the|a|an)\s+)?'
    r'(?P<target>[a-z][a-z0-9]*(?:-[a-z0-9]+)*(?: [a-z0-9]+(?:-[a-z0-9]+)*){0,5}?)'
    r'(?:,?\s+please)?[.!?]?'
)
_OPEN_EXCLUSIONS = re.compile(
    r'\b(?:and|or|nor|then|also|instead|but|either|both|another|other|not|never|no|'
    r'none|without|except|cancel|stop|ignore|avoid|find|go|head|take|locate|show|'
    r'look|bring|move|come|search|approach|please|reachy|the|a|an|to|for|of|in|on|'
    r'at|near|beside|behind|under|above|next|from|with|this|that|these|those|'
    r'two|three|four|five|six|seven|eight|nine|ten|all|some|any|several|many)\b'
)


def open_target(text):
    """Extract one short English object description from an explicit command."""
    if len(text) > 160:
        return None
    match = _OPEN_COMMAND.fullmatch(' '.join(text.lower().split()))
    if match is None:
        return None
    target = match['target']
    if len(target) > 48 or _OPEN_EXCLUSIONS.search(target):
        return None
    return target
