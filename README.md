# Homework 2 — Chemical Information Chatbot Agent

## Group Members
- Miles Huang
- Matthew Anderson
- Pei Yu Hsueh
- Armineh Rezagholilalani

## System Prompt Strategy

TODO

## Tool Routing Approach

TODO

## Additional Feature 1 — Conversation Memory

The agent remembers the molecules and properties of the last question it
answered, so a follow-up can leave out whatever the user does not restate.
Every answered turn becomes the context for the next one, so after "What is the molecular weight of CCO?" the prompt "How about c1ccccc1?" reports the molecular weight of benzene, a following "And the TPSA?" reports the TPSA of benzene rather than of CCO, and "Is it drug-like?" then assesses benzene. Technically, the state lives in
`ConversationMemory` in `conversation_memory.py`, which stores only the SMILES
strings and property names of the most recent answered turn; failed turns never
overwrite it. The model is instructed to leave the field the user omitted as an
empty string and to set a `follow_up` flag, but the substitution itself is done
in Python by `resolve_references`, between parsing the model's JSON and
validating it, so the answer does not depend on the model recalling earlier
text. Memory is consulted only when the user's wording contains an explicit
follow-up cue (configured in `FOLLOW_UP_CUE_PATTERNS`) and the model's JSON
carries a reference signal; a self-contained question such as "What is the
molecular weight?" therefore still asks for a SMILES string instead of silently
reusing an earlier molecule. To try it, start the agent as usual
(`python Homework2.py`), ask a normal property question, then ask a follow-up
such as "How about CCO?". Typing `reset` (or `clear`) forgets the context.

## Additional Feature 2 — Drug-Likeness Assessment

Asking "Is CCO drug-like?", "Does aspirin obey the rule of five?" or
"Assess the drug-likeness of <SMILES>" routes to a `drug_likeness` assessment
instead of a single descriptor. The agent prints a rule-by-rule table (rule
set, property, value, threshold, pass/fail), the violation count per rule set,
a QED score, and an overall verdict. Three  criteria are applied here. First, the
Lipinski rule of five (MW <= 500, logP <= 5, HBD <= 5, HBA <= 10), which conventionally allows at most
one violation. Second, the Veber rules (TPSA <= 140 Å², rotatable bonds <= 10), which capture the oral-bioavailability
axis the rule of five misses. Third is Quantitative Estimate of Drug-Likeness (QED), which is a continuous desirability score reported against the usual 0.5 reference rather than as a hard cutoff. Other filters such as Ghose, Egan and
Muegge were considered and left out, since Ro5, Veber, and QED combined already
cover both hard-rule and continuous scoring without adding a near-duplicate
filter. Technically, every threshold lives in the `DRUGLIKENESS_RULE_SETS`
configuration block at the top of `agent_functions.py`, and each rule reads its
value through the same `get_property_rdkit` call used for the eight supported
properties, so a rule can never disagree with the property table. No package
beyond the existing `environment.yml` is needed (QED ships with RDKit). To try
it, start the agent and ask "Is CC(=O)Oc1ccccc1C(=O)O drug-like?".

## LLM/Generative AI Use

TODO
