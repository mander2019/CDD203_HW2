"""Unit tests for the two extra features, with no model loading.

Run with:
    python -m unittest test_agent_functions -v

The conversation-memory tests need only the standard library. The
drug-likeness tests need RDKit and are skipped automatically when RDKit is not
installed, so the file can be run in a bare environment too.
"""

import json
import unittest

import conversation_memory

try:
    import agent_functions
    RDKIT_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the environment
    agent_functions = None
    RDKIT_AVAILABLE = False

PROPERTY_NAMES = {
    "molecular_weight",
    "logP",
    "TPSA",
    "hydrogen_bond_donors",
    "hydrogen_bond_acceptors",
    "rotatable_bonds",
    "rings",
    "aromatic_rings",
    "drug_likeness",
}


def memory_with(smiles, properties):
    memory = conversation_memory.ConversationMemory()
    memory.remember(
        [
            {"smiles": smiles_string, "property": property_name}
            for smiles_string in smiles
            for property_name in properties
        ]
    )
    return memory


class FollowUpCueTests(unittest.TestCase):
    def test_cues_are_recognized(self):
        for prompt in (
            "How about CCO?",
            "what about c1ccccc1",
            "And the TPSA?",
            "Same for CC(=O)O",
            "Is it drug-like?",
            "How many rings does it have?",
            "also for CCC",
        ):
            self.assertTrue(
                conversation_memory.has_follow_up_cue(prompt), prompt
            )

    def test_self_contained_prompts_have_no_cue(self):
        for prompt in (
            "What is the molecular weight?",
            "Calculate the logP.",
            "How many rings does the molecule have?",
            "Tell me the TPSA and hydrogen bond donors.",
            "What is the molecular weight of CCO?",
            "Give me all eight chemical properties for CCO.",
        ):
            self.assertFalse(
                conversation_memory.has_follow_up_cue(prompt), prompt
            )

    def test_reset_commands(self):
        self.assertTrue(conversation_memory.is_reset_command("reset"))
        self.assertTrue(conversation_memory.is_reset_command("  Clear "))
        self.assertFalse(conversation_memory.is_reset_command("reset the logP"))


class ResolveReferencesTests(unittest.TestCase):
    def resolve(self, prompt, requests, memory, follow_up=True):
        return conversation_memory.resolve_references(
            prompt,
            {"requests": requests, "follow_up": follow_up},
            memory,
            PROPERTY_NAMES,
        )

    def test_new_smiles_reuses_remembered_properties(self):
        memory = memory_with(["CCO"], ["molecular_weight"])
        resolved = self.resolve(
            "How about CCC?", [{"smiles": "CCC", "property": ""}], memory
        )
        self.assertEqual(
            resolved, [{"smiles": "CCC", "property": "molecular_weight"}]
        )

    def test_new_property_reuses_remembered_smiles(self):
        memory = memory_with(["CCO"], ["molecular_weight"])
        resolved = self.resolve(
            "And the TPSA?", [{"smiles": "", "property": "TPSA"}], memory
        )
        self.assertEqual(resolved, [{"smiles": "CCO", "property": "TPSA"}])

    def test_several_remembered_properties_are_all_applied(self):
        memory = memory_with(["CCO"], ["molecular_weight", "TPSA"])
        resolved = self.resolve(
            "What about c1ccccc1?", [{"smiles": "c1ccccc1", "property": ""}], memory
        )
        self.assertEqual(
            resolved,
            [
                {"smiles": "c1ccccc1", "property": "molecular_weight"},
                {"smiles": "c1ccccc1", "property": "TPSA"},
            ],
        )

    def test_drug_likeness_follow_up(self):
        memory = memory_with(["CCO"], ["molecular_weight"])
        resolved = self.resolve(
            "Is it drug-like?",
            [{"smiles": "", "property": "drug_likeness"}],
            memory,
        )
        self.assertEqual(
            resolved, [{"smiles": "CCO", "property": "drug_likeness"}]
        )

    def test_complete_request_is_left_alone(self):
        memory = memory_with(["CCO"], ["molecular_weight"])
        requests = [{"smiles": "CCC", "property": "logP"}]
        self.assertEqual(self.resolve("How about the logP of CCC?", requests, memory),
                         requests)

    def test_no_cue_means_no_substitution(self):
        """The existing "please give me a SMILES" behavior must survive."""
        memory = memory_with(["CCO"], ["molecular_weight"])
        requests = [{"smiles": "", "property": "molecular_weight"}]
        self.assertEqual(
            self.resolve("What is the molecular weight?", requests, memory),
            requests,
        )

    def test_empty_memory_means_no_substitution(self):
        memory = conversation_memory.ConversationMemory()
        requests = [{"smiles": "CCO", "property": ""}]
        self.assertEqual(self.resolve("How about CCO?", requests, memory), requests)

    def test_no_reference_signal_means_no_substitution(self):
        memory = memory_with(["CCO"], ["molecular_weight"])
        requests = [{"smiles": "CCC", "property": "logP"}]
        self.assertEqual(
            self.resolve("How about CCC?", requests, memory, follow_up=False),
            requests,
        )

    def test_failed_turn_does_not_overwrite_memory(self):
        memory = memory_with(["CCO"], ["molecular_weight"])
        memory.remember([{"smiles": "", "property": "TPSA"}])
        self.assertEqual(memory.smiles, ["CCO"])
        self.assertEqual(memory.properties, ["molecular_weight"])


@unittest.skipUnless(RDKIT_AVAILABLE, "RDKit is not installed")
class PrepareRequestsTests(unittest.TestCase):
    def test_existing_behavior_without_memory(self):
        response = json.dumps(
            {"requests": [{"smiles": "CCO", "property": "molecular_weight"}]}
        )
        requests, message = agent_functions.prepare_requests(response)
        self.assertIsNone(message)
        self.assertEqual(requests[0]["smiles"], "CCO")

    def test_invalid_smiles_still_rejected(self):
        response = json.dumps(
            {"requests": [{"smiles": "C1CC", "property": "rings"}]}
        )
        _, message = agent_functions.prepare_requests(response)
        self.assertIn("not a valid SMILES", message)

    def test_missing_smiles_still_asks_for_one(self):
        memory = memory_with(["CCO"], ["molecular_weight"])
        response = json.dumps(
            {"requests": [{"smiles": "", "property": "molecular_weight"}]}
        )
        _, message = agent_functions.prepare_requests(
            response, "What is the molecular weight?", memory
        )
        self.assertIn("valid SMILES", message)

    def test_unsupported_property_still_rejected(self):
        response = json.dumps(
            {"requests": [{"smiles": "CCO", "property": "boiling point"}]}
        )
        _, message = agent_functions.prepare_requests(response)
        self.assertIn("I can only answer questions", message)

    def test_follow_up_flag_does_not_break_the_schema_check(self):
        response = json.dumps(
            {
                "requests": [{"smiles": "CCO", "property": "TPSA"}],
                "follow_up": False,
            }
        )
        _, message = agent_functions.prepare_requests(response)
        self.assertIsNone(message)

    def test_unexpected_key_is_still_an_error(self):
        response = json.dumps(
            {"requests": [{"smiles": "CCO", "property": "TPSA"}], "extra": 1}
        )
        _, message = agent_functions.prepare_requests(response)
        self.assertTrue(message.startswith("Error:"))

    def test_memory_resolution_end_to_end(self):
        memory = memory_with(["CCO"], ["molecular_weight"])
        response = json.dumps(
            {"requests": [{"smiles": "c1ccccc1", "property": ""}], "follow_up": True}
        )
        requests, message = agent_functions.prepare_requests(
            response, "How about c1ccccc1?", memory
        )
        self.assertIsNone(message)
        self.assertEqual(
            requests, [{"smiles": "c1ccccc1", "property": "molecular_weight"}]
        )


@unittest.skipUnless(RDKIT_AVAILABLE, "RDKit is not installed")
class DrugLikenessTests(unittest.TestCase):
    def assessment(self, smiles):
        return agent_functions.assess_drug_likeness(smiles)

    def test_ethanol_is_drug_like_by_the_rules(self):
        assessment = self.assessment("CCO")
        self.assertTrue(assessment["drug_like"])
        for rule_set in assessment["rule_sets"]:
            self.assertEqual(rule_set["violations"], 0)

    def test_values_match_the_property_calculation(self):
        assessment = self.assessment("CC(=O)Oc1ccccc1C(=O)O")  # aspirin
        for rule_set in assessment["rule_sets"]:
            for rule in rule_set["rules"]:
                self.assertEqual(
                    rule["value"],
                    agent_functions.get_property_rdkit("CC(=O)Oc1ccccc1C(=O)O",
                                                       rule["property"]),
                )

    def test_large_molecule_fails_lipinski(self):
        # Cyclosporine-like long peptide chain: well over the Ro5 limits.
        smiles = "C" * 60
        assessment = self.assessment(smiles)
        lipinski = assessment["rule_sets"][0]
        self.assertFalse(lipinski["passed"])
        self.assertFalse(assessment["drug_like"])

    def test_invalid_smiles_returns_none(self):
        self.assertIsNone(self.assessment("C1CC"))

    def test_qed_is_reported(self):
        assessment = self.assessment("CC(=O)Oc1ccccc1C(=O)O")
        self.assertIsNotNone(assessment["qed"])
        self.assertGreaterEqual(assessment["qed"], 0.0)
        self.assertLessEqual(assessment["qed"], 1.0)

    def test_thresholds_come_from_the_config_block(self):
        lipinski = agent_functions.DRUGLIKENESS_RULE_SETS[0]
        thresholds = {
            rule["property"]: rule["threshold"] for rule in lipinski["rules"]
        }
        self.assertEqual(thresholds["molecular_weight"], 500.0)
        self.assertEqual(thresholds["logP"], 5.0)
        self.assertEqual(lipinski["max_violations"], 1)


if __name__ == "__main__":
    unittest.main()
