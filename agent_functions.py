import json
import logging
import operator

import conversation_memory
from rdkit import Chem
from rdkit.Chem import Descriptors, QED
import re

JSON_SCHEMA = {"requests": list}

# Optional top-level keys the model may add. "follow_up" supports the
# conversation-memory feature (see conversation_memory.py).
OPTIONAL_JSON_KEYS = frozenset({"follow_up"})

PROPERTIES = (
    "molecular_weight",
    "logP",
    "TPSA",
    "hydrogen_bond_donors",
    "hydrogen_bond_acceptors",
    "rotatable_bonds",
    "rings",
    "aromatic_rings",
)

# ---------------------------------------------------------------------------
# Drug-likeness configuration  <-- EDIT ME to change rules or thresholds
# ---------------------------------------------------------------------------
# Feature 2 of the two extra features. Every threshold lives in this block so
# that none of them is buried in the assessment logic below. Each rule reuses
# one of the eight descriptors the agent already computes with RDKit.
#
# Literature:
#   Lipinski et al., Adv. Drug Deliv. Rev. 23 (1997) 3-25  - rule of five,
#       conventionally applied allowing at most one violation.
#   Veber et al., J. Med. Chem. 45 (2002) 2615-2623 - polar surface area and
#       rotatable-bond limits for oral bioavailability.
#   Bickerton et al., Nat. Chem. 4 (2012) 90-98 - QED, a continuous
#       quantitative estimate of drug-likeness rather than a hard cutoff.
ASSESSMENTS = ("drug_likeness",)

DRUGLIKENESS_RULE_SETS = (
    {
        "name": "Lipinski rule of five",
        "citation": "Lipinski et al. 1997",
        "max_violations": 1,
        "rules": (
            {"property": "molecular_weight", "operator": "<=", "threshold": 500.0},
            {"property": "logP", "operator": "<=", "threshold": 5.0},
            {"property": "hydrogen_bond_donors", "operator": "<=", "threshold": 5},
            {"property": "hydrogen_bond_acceptors", "operator": "<=", "threshold": 10},
        ),
    },
    {
        "name": "Veber rules",
        "citation": "Veber et al. 2002",
        "max_violations": 0,
        "rules": (
            {"property": "TPSA", "operator": "<=", "threshold": 140.0},
            {"property": "rotatable_bonds", "operator": "<=", "threshold": 10},
        ),
    },
)

# QED is reported as a score, not a pass/fail rule. Scores at or above this
# reference value are commonly described as drug-like.
DRUGLIKENESS_QED_REFERENCE = 0.5

RULE_OPERATORS = {
    "<=": operator.le,
    "<": operator.lt,
    ">=": operator.ge,
    ">": operator.gt,
}


# JSON validation for model response

def json_validation(response):
    """Validate the JSON response from the model."""

    try:
        response_json = json.loads(response)
    except json.JSONDecodeError:
        return "Error: The model's response is not valid JSON."

    if not isinstance(response_json, dict):
        return "Error: The model's response JSON must be an object."

    if not set(JSON_SCHEMA) <= set(response_json) or (
        set(response_json) - set(JSON_SCHEMA) - OPTIONAL_JSON_KEYS
    ):
        return "Error: The model's response JSON does not have the expected keys."

    return validate_requests(response_json["requests"])


def validate_requests(requests):
    """Validate the request list, after any conversation-memory resolution."""
    if not isinstance(requests, list):
        return "Error: The 'requests' field must be a list."

    if not requests:
        return "I can only answer questions about the supported chemical properties."

    invalid_smiles = []
    allowed_properties = set(PROPERTIES) | set(ASSESSMENTS)

    for request in requests:
        if not isinstance(request, dict) or set(request) != {"smiles", "property"}:
            return "Error: Each request must contain exactly 'smiles' and 'property'."

        smiles_string = request["smiles"]
        property_name = request["property"]

        if not isinstance(property_name, str):
            return "Error: Property names must be strings."

        if property_name not in allowed_properties:
            return (
                "I can only answer questions about these supported properties: "
                f"{', '.join(PROPERTIES)}, and drug-likeness assessment."
            )

        if not isinstance(smiles_string, str) or not smiles_string.strip():
            return "Please provide a valid SMILES string."

        if Chem.MolFromSmiles(smiles_string) is None:
            invalid_smiles.append(smiles_string)

    if invalid_smiles:
        return (f"'{', '.join(invalid_smiles)}' is not a valid SMILES string. "
                "Please provide a valid SMILES string.")

    return None


def validate_model_response(response):
    """Run JSON validation and convert expected validation exceptions to errors."""
    try:
        return json_validation(response)
    except (TypeError, ValueError):
        logging.exception("Model response validation raised an exception.")
        return "Error: The model's response could not be validated."


def prepare_requests(response, prompt="", memory=None):
    """Parse, memory-resolve and validate the model's response in one step.

    Returns ``(requests, message)``. ``message`` is None when the requests are
    ready to process, a string starting with "Error:" when the model should be
    asked to try again, and a user-facing sentence otherwise. With no memory
    (or no follow-up cue in ``prompt``) this behaves exactly like
    ``validate_model_response``.
    """
    try:
        response_json = json.loads(response)
    except json.JSONDecodeError:
        return [], "Error: The model's response is not valid JSON."

    if not isinstance(response_json, dict):
        return [], "Error: The model's response JSON must be an object."

    if not set(JSON_SCHEMA) <= set(response_json) or (
        set(response_json) - set(JSON_SCHEMA) - OPTIONAL_JSON_KEYS
    ):
        return [], "Error: The model's response JSON does not have the expected keys."

    requests = response_json["requests"]
    if memory is not None:
        try:
            requests = conversation_memory.resolve_references(
                prompt,
                {"requests": requests, "follow_up": response_json.get("follow_up")},
                memory,
                set(PROPERTIES) | set(ASSESSMENTS),
            )
        except (TypeError, ValueError, AttributeError):
            logging.exception("Conversation-memory resolution failed.")
            requests = response_json["requests"]

    try:
        return requests, validate_requests(requests)
    except (TypeError, ValueError):
        logging.exception("Model response validation raised an exception.")
        return requests, "Error: The model's response could not be validated."

# Text formatting functions

def format_property_value(property_name, value):
    """Format an RDKit descriptor for readable terminal output."""
    if property_name == "molecular_weight":
        return f"{value:.3f} g/mol"

    if property_name == "logP":
        return f"{value:.4f}"

    if property_name == "TPSA":
        return f"{value:.2f} Å²"

    # Count-based properties
    return str(int(value))

def print_properties_table(
    smiles, output_properties, tone="neutral"
):
    """Print an aligned table using only built-in Python functionality."""
    descriptor_properties = [
        property_data
        for property_data in output_properties
        if property_data["property"] not in ASSESSMENTS
    ]
    assessments = [
        property_data
        for property_data in output_properties
        if property_data["property"] in ASSESSMENTS
    ]

    if descriptor_properties:
        print_descriptor_table(smiles, descriptor_properties, tone)
        if assessments:
            print()

    for assessment in assessments:
        print_drug_likeness_table(smiles, assessment["value"])

    if not descriptor_properties and not assessments:
        print(f"No properties could be calculated for {smiles}.")


def print_descriptor_table(smiles, output_properties, tone):
    """Print the table of plain RDKit descriptor values."""
    headers = ["Property", "Value"]

    rows = [
        [
            property_data["property"],
            format_property_value(
                property_data["property"],
                property_data["value"],
            ),
        ]
        for property_data in output_properties
    ]

    if not rows:
        print(f"No properties could be calculated for {smiles}.")
        return

    column_widths = [
        max(
            len(headers[column_index]),
            *(len(row[column_index]) for row in rows),
        )
        for column_index in range(len(headers))
    ]

    header_line = " | ".join(
        headers[column_index].ljust(column_widths[column_index])
        for column_index in range(len(headers))
    )

    separator_line = "-+-".join(
        "-" * column_width
        for column_width in column_widths
    )
    print(get_tone_intro(tone, smiles))
    print(header_line)
    print(separator_line)

    for row in rows:
        print(
            " | ".join(
                row[column_index].ljust(column_widths[column_index])
                for column_index in range(len(row))
            )
        )

def print_properties_tables(
    all_output_properties, tone="neutral"
):
    for smiles, output_properties in all_output_properties:
        print_properties_table(
            smiles, output_properties, tone
        )
        print()

def group_requests(requests):
    """Group unique supported property requests by SMILES string."""
    properties_by_smiles = {}
    seen_requests = set()
    for request in requests:
        smiles_string = request["smiles"]
        property_name = request["property"]
        if property_name not in PROPERTIES and property_name not in ASSESSMENTS:
            raise ValueError(f"Unsupported chemical property: {property_name}")
        request_pair = (smiles_string, property_name)
        if request_pair in seen_requests:
            continue
        seen_requests.add(request_pair)
        properties_by_smiles.setdefault(smiles_string, []).append(property_name)

    return properties_by_smiles

async def get_property_mcp(client, smiles, property_name):
    """Calculate one chemical property using the RDKit MCP server."""
    result = await client.call_tool(
        "chemical_property",
        {"smiles": smiles, "property_name": property_name},
    )

    if result.is_error:
        error_messages = [
            block.text
            for block in result.content
            if block.type == "text"
        ]
        detail = "; ".join(error_messages) or "The MCP tool returned an error."
        raise RuntimeError(
            f"MCP chemical_property failed for {smiles} ({property_name}): {detail}"
        )

    data = result.structured_content
    if not isinstance(data, dict) or "result" not in data:
        raise RuntimeError(
            f"MCP chemical_property returned no result for {smiles} ({property_name})."
        )

    value = data["result"]
    if not isinstance(value, (int, float)):
        raise TypeError(
            f"MCP chemical_property returned a non-numeric result for "
            f"{smiles} ({property_name})."
        )
    return value


async def get_drug_likeness_mcp(client, smiles):
    """Evaluate drug-likeness using the RDKit MCP server."""
    result = await client.call_tool("drug_likeness", {"smiles": smiles})

    if result.is_error:
        error_messages = [
            block.text
            for block in result.content
            if block.type == "text"
        ]
        detail = "; ".join(error_messages) or "The MCP tool returned an error."
        raise RuntimeError(
            f"MCP drug_likeness failed for {smiles}: {detail}"
        )

    data = result.structured_content
    if not isinstance(data, dict):
        raise RuntimeError(
            f"MCP drug_likeness returned no assessment for {smiles}."
        )

    required_fields = {"rule_sets", "qed", "qed_reference", "drug_like"}
    if not required_fields <= data.keys():
        raise RuntimeError(
            f"MCP drug_likeness returned an incomplete assessment for {smiles}."
        )
    return data


async def process_requests_mcp(requests, client):
    """Process unique property requests using the RDKit MCP server."""
    properties_by_smiles = group_requests(requests)
    all_output_properties = []

    for smiles_string, properties in properties_by_smiles.items():
        output_properties = []
        for property_name in properties:
            if property_name in ASSESSMENTS:
                value = await get_drug_likeness_mcp(client, smiles_string)
            else:
                value = await get_property_mcp(
                    client,
                    smiles_string,
                    property_name,
                )
            output_properties.append({
                "property": property_name,
                "value": value,
            })
        all_output_properties.append((smiles_string, output_properties))

    return all_output_properties

def get_property_rdkit(smiles, property_name):
    """Calculate a single chemical property using RDKit."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    if property_name == "molecular_weight":
        return Descriptors.MolWt(mol)
    elif property_name == "logP":
        return Descriptors.MolLogP(mol)
    elif property_name == "TPSA":
        return Descriptors.TPSA(mol)
    elif property_name == "hydrogen_bond_donors":
        return Descriptors.NumHDonors(mol)
    elif property_name == "hydrogen_bond_acceptors":
        return Descriptors.NumHAcceptors(mol)
    elif property_name == "rotatable_bonds":
        return Descriptors.NumRotatableBonds(mol)
    elif property_name == "rings":
        return Descriptors.RingCount(mol)
    elif property_name == "aromatic_rings":
        return Descriptors.NumAromaticRings(mol)
    else:
        return None

## Tone mirroring

def detect_tone(prompt):
    """Detect the user's communication style."""

    text = prompt.lower().strip()

    if re.search(
        r"\b(hey|hi|yo|thanks|buddy|lol)\b",
        text
    ):
        return "casual"

    if re.search(
        r"\b(please|kindly|could you|would you)\b",
        text
    ):
        return "formal"

    if len(text.split()) <= 5:
        return "concise"

    return "neutral"

    
def get_tone_intro(tone, smiles):
    """Generate an introduction without changing results."""

    if tone == "casual":
        return f"Sure! Here's what I got for {smiles}:"

    if tone == "formal":
        return (
            f"The requested chemical properties "
            f"for {smiles} are provided below:"
        )

    if tone == "concise":
        return f"{smiles}:"

    return (
        f"Here are the calculated properties "
        f"for {smiles}:"
    )


# Drug-likeness assessment (feature 2)

def assess_drug_likeness(smiles):
    """Evaluate the configured drug-likeness rule sets for one molecule.

    Every value comes from the same descriptor calculation the agent already
    uses, so a rule can never disagree with the property table.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    rule_sets = []
    drug_like = True

    for rule_set in DRUGLIKENESS_RULE_SETS:
        evaluated_rules = []
        violations = 0

        for rule in rule_set["rules"]:
            property_name = rule["property"]
            value = get_property_rdkit(smiles, property_name)

            compare = RULE_OPERATORS[rule["operator"]]
            passed = None if value is None else bool(compare(value, rule["threshold"]))
            if passed is False:
                violations += 1

            evaluated_rules.append({
                "property": property_name,
                "value": value,
                "operator": rule["operator"],
                "threshold": rule["threshold"],
                "passed": passed,
            })

        max_violations = rule_set["max_violations"]
        rule_set_passed = violations <= max_violations
        drug_like = drug_like and rule_set_passed

        rule_sets.append({
            "name": rule_set["name"],
            "citation": rule_set["citation"],
            "rules": evaluated_rules,
            "violations": violations,
            "max_violations": max_violations,
            "passed": rule_set_passed,
        })

    try:
        qed_score = QED.qed(mol)
    except (ValueError, RuntimeError):
        logging.exception("QED could not be calculated for %s.", smiles)
        qed_score = None

    return {
        "rule_sets": rule_sets,
        "qed": qed_score,
        "qed_reference": DRUGLIKENESS_QED_REFERENCE,
        "drug_like": drug_like,
    }


def format_threshold(rule):
    """Render a rule's threshold for the drug-likeness table."""
    threshold = rule["threshold"]
    if isinstance(threshold, float) and not threshold.is_integer():
        threshold_text = f"{threshold:g}"
    else:
        threshold_text = str(int(threshold))
    return f"{rule['operator']} {threshold_text}"


def print_drug_likeness_table(smiles, assessment):
    """Print the rule-by-rule drug-likeness assessment for one molecule."""
    if not assessment:
        print(f"Drug-likeness could not be assessed for {smiles}.")
        return

    rows = []
    for rule_set in assessment["rule_sets"]:
        for rule in rule_set["rules"]:
            if rule["value"] is None:
                value_text = "unavailable"
                result_text = "unknown"
            else:
                value_text = format_property_value(rule["property"], rule["value"])
                result_text = "pass" if rule["passed"] else "FAIL"
            rows.append([
                rule_set["name"],
                rule["property"],
                value_text,
                format_threshold(rule),
                result_text,
            ])

    headers = ["Rule set", "Property", "Value", "Threshold", "Result"]
    column_widths = [
        max(len(headers[column_index]), *(len(row[column_index]) for row in rows))
        for column_index in range(len(headers))
    ]

    print(f"Here is the drug-likeness assessment for {smiles}:")
    print(" | ".join(
        headers[column_index].ljust(column_widths[column_index])
        for column_index in range(len(headers))
    ))
    print("-+-".join("-" * column_width for column_width in column_widths))
    for row in rows:
        print(" | ".join(
            row[column_index].ljust(column_widths[column_index])
            for column_index in range(len(row))
        ))

    for rule_set in assessment["rule_sets"]:
        allowance = (
            f" (up to {rule_set['max_violations']} violation allowed)"
            if rule_set["max_violations"]
            else ""
        )
        print(
            f"{rule_set['name']} ({rule_set['citation']}): "
            f"{'pass' if rule_set['passed'] else 'fail'} with "
            f"{rule_set['violations']} violation(s){allowance}."
        )

    if assessment["qed"] is not None:
        qed_score = assessment["qed"]
        comparison = (
            "at or above" if qed_score >= assessment["qed_reference"] else "below"
        )
        print(
            f"QED score (Bickerton et al. 2012): {qed_score:.3f}, {comparison} the "
            f"{assessment['qed_reference']:g} drug-like reference."
        )

    verdict = (
        "passes all configured drug-likeness rules"
        if assessment["drug_like"]
        else "does not pass all configured drug-likeness rules"
    )
    print(f"Overall: {smiles} {verdict}.")
