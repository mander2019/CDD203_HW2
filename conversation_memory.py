"""Conversation memory for the Chemical Information Chatbot Agent.

Feature 1 of the two extra features. The agent remembers the molecules and
properties of the last successfully answered turn, so a follow-up such as
"How about CCO?" or "and the TPSA?" is resolved against the previous question
instead of being rejected for missing information.

Design notes
------------
* The model is asked to leave a field empty when the user refers back to the
  previous turn (an empty ``property`` for "how about CCO?", an empty
  ``smiles`` for "and the TPSA?"). The substitution itself is done here in
  Python so that the answer is deterministic and does not depend on the model
  recalling earlier text correctly.
* Memory is consulted only when the user's wording contains an explicit
  follow-up cue AND the model's JSON carries a reference signal. A bare
  question such as "What is the molecular weight?" therefore behaves exactly
  as it did before this feature existed: the agent asks for a SMILES string.
* Only the most recent answered turn is kept. Turns that failed validation or
  produced no table never overwrite the remembered context.
"""

import re

# ---------------------------------------------------------------------------
# Configuration  <-- EDIT ME to change how follow-ups are recognized
# ---------------------------------------------------------------------------
# Phrases that mark a prompt as referring back to the previous question. The
# cue must be present in the user's own wording for memory to be used at all.
FOLLOW_UP_CUE_PATTERNS = (
    r"\bhow about\b",
    r"\bwhat about\b",
    r"\bhows about\b",
    r"\band for\b",
    r"\balso for\b",
    r"\bsame for\b",
    r"\bsame (?:thing|question|property|properties)\b",
    r"\bdo (?:the|that) same\b",
    r"\bfor (?:that|this|it|those|these) (?:one|molecule|compound)?\b",
    r"\bwhat about it\b",
    r"\bagain for\b",
    r"\bthat (?:one|molecule|compound)\b",
    # Pronoun references such as "Is it drug-like?" or "does it have".
    r"\b(?:is|are|was|were|does|do|did|would|about|of|for)\s+(?:it|that|this|those|these)(?![\w-])",
    r"\bthis (?:one|molecule|compound)\b",
    r"^\s*(?:and|also|plus|now)\b",
)

# Words that clear the remembered context.
RESET_COMMANDS = frozenset({"reset", "clear", "forget", "new", "start over"})

_COMPILED_CUES = tuple(
    re.compile(pattern, re.IGNORECASE) for pattern in FOLLOW_UP_CUE_PATTERNS
)


def has_follow_up_cue(prompt):
    """Return True when the user's wording refers back to the previous turn."""
    if not isinstance(prompt, str):
        return False
    return any(cue.search(prompt) for cue in _COMPILED_CUES)


def is_reset_command(prompt):
    """Return True when the user asked to forget the conversation context."""
    if not isinstance(prompt, str):
        return False
    return prompt.strip().lower().strip("!.?") in RESET_COMMANDS


class ConversationMemory:
    """Remember the molecules and properties of the last answered turn."""

    def __init__(self):
        self.smiles = []
        self.properties = []

    def has_context(self):
        """Return True when there is a previous turn to refer back to."""
        return bool(self.smiles) and bool(self.properties)

    def clear(self):
        """Forget the previous turn."""
        self.smiles = []
        self.properties = []

    def remember(self, requests):
        """Store the SMILES strings and properties of an answered turn.

        ``requests`` is the resolved list of {"smiles", "property"} dicts that
        was actually computed, so memory always reflects what the user saw.
        """
        smiles = []
        properties = []
        for request in requests:
            smiles_string = request.get("smiles", "")
            property_name = request.get("property", "")
            if smiles_string and smiles_string not in smiles:
                smiles.append(smiles_string)
            if property_name and property_name not in properties:
                properties.append(property_name)

        if smiles and properties:
            self.smiles = smiles
            self.properties = properties

    def context_sentence(self):
        """Describe the previous turn in one line for the model's prompt."""
        if not self.has_context():
            return ""
        return (
            "Context from the previous question: the user asked for "
            f"{', '.join(self.properties)} for {', '.join(self.smiles)}."
        )


def _reference_signal(requests, follow_up_flag, known_names):
    """Return True when the model's JSON looks like a reference to memory.

    Either the model set the ``follow_up`` flag, or it produced an item that
    is incomplete in a way that only a reference can explain: a SMILES with no
    property, or a known property with no SMILES.
    """
    if follow_up_flag is True:
        return True

    for request in requests:
        if not isinstance(request, dict):
            continue
        smiles_string = str(request.get("smiles", "") or "").strip()
        property_name = str(request.get("property", "") or "").strip()
        if smiles_string and not property_name:
            return True
        if not smiles_string and property_name in known_names:
            return True

    return False


def resolve_references(prompt, response_json, memory, known_names):
    """Fill in fields the user left implicit, using the remembered turn.

    Returns the possibly rewritten list of requests. When the prompt carries
    no follow-up cue, when memory is empty, or when the model's JSON shows no
    reference signal, the requests are returned unchanged so that existing
    behavior is preserved exactly.
    """
    requests = response_json.get("requests")
    if not isinstance(requests, list):
        return requests

    if not memory.has_context() or not has_follow_up_cue(prompt):
        return requests

    if not _reference_signal(requests, response_json.get("follow_up"), known_names):
        return requests

    resolved = []
    seen = set()

    def add(smiles_string, property_name):
        if not isinstance(smiles_string, str) or not isinstance(property_name, str):
            # Not hashable in a meaningful way; validation will report it.
            resolved.append({"smiles": smiles_string, "property": property_name})
            return
        pair = (smiles_string, property_name)
        if pair not in seen:
            seen.add(pair)
            resolved.append({"smiles": smiles_string, "property": property_name})

    for request in requests:
        if not isinstance(request, dict) or set(request) != {"smiles", "property"}:
            # Leave malformed items alone; validation reports them.
            resolved.append(request)
            continue

        smiles_string = request["smiles"]
        property_name = request["property"]
        smiles_is_text = isinstance(smiles_string, str) and smiles_string.strip()
        property_is_text = isinstance(property_name, str) and property_name.strip()

        if smiles_is_text and not property_is_text:
            # "How about CCO?" -> reuse the remembered properties.
            for remembered_property in memory.properties:
                add(smiles_string, remembered_property)
        elif property_is_text and not smiles_is_text and property_name in known_names:
            # "And the TPSA?" -> reuse the remembered molecules.
            for remembered_smiles in memory.smiles:
                add(remembered_smiles, property_name)
        else:
            add(smiles_string, property_name)

    return resolved
