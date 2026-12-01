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
After "What is the molecular weight of CCO?", the prompt "How about c1ccccc1?"
reports the molecular weight of benzene, "And the TPSA?" reports the TPSA of
CCO, and "Is it drug-like?" assesses CCO. Technically, the state lives in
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
a QED score, and an overall verdict. Three literature criteria are applied: the
Lipinski rule of five (MW <= 500, logP <= 5, HBD <= 5, HBA <= 10; Lipinski et
al., *Adv. Drug Deliv. Rev.* 23 (1997) 3-25), conventionally allowing at most
one violation; the Veber rules (TPSA <= 140 Å², rotatable bonds <= 10; Veber et
al., *J. Med. Chem.* 45 (2002) 2615-2623), which capture the oral-bioavailability
axis the rule of five misses; and QED (Bickerton et al., *Nat. Chem.* 4 (2012)
90-98), a continuous desirability score reported against the usual 0.5
reference rather than as a hard cutoff. Other filters such as Ghose, Egan and
Muegge were considered and left out, since Ro5 plus Veber plus QED already
covers both hard-rule and continuous scoring without adding a near-duplicate
filter. Technically, every threshold lives in the `DRUGLIKENESS_RULE_SETS`
configuration block at the top of `agent_functions.py`, and each rule reads its
value through the same `get_property_rdkit` call used for the eight supported
properties, so a rule can never disagree with the property table. No package
beyond the existing `environment.yml` is needed (QED ships with RDKit). To try
it, start the agent and ask "Is CC(=O)Oc1ccccc1C(=O)O drug-like?".

## LLM/Generative AI Use

TODO
