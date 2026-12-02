import json
import logging
from rdkit import Chem
from rdkit.Chem import Descriptors
import re

JSON_SCHEMA = {"requests": list}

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


# JSON validation for model response

def json_validation(response):
    """Validate the JSON response from the model."""

    try:
        response_json = json.loads(response)
    except json.JSONDecodeError:
        return "Error: The model's response is not valid JSON."

    if not isinstance(response_json, dict):
        return "Error: The model's response JSON must be an object."

    if set(response_json) != set(JSON_SCHEMA):
        return "Error: The model's response JSON does not have the expected keys."

    requests = response_json["requests"]
    if not isinstance(requests, list):
        return "Error: The 'requests' field must be a list."

    if not requests:
        return "I can only answer questions about the supported chemical properties."

    invalid_smiles = []
    allowed_properties = set(PROPERTIES)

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
                f"{', '.join(PROPERTIES)}."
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
        if property_name not in PROPERTIES:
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


async def process_requests_mcp(requests, client):
    """Process unique property requests using the RDKit MCP server."""
    properties_by_smiles = group_requests(requests)
    all_output_properties = []

    for smiles_string, properties in properties_by_smiles.items():
        output_properties = []
        for property_name in properties:
            value = await get_property_mcp(client, smiles_string, property_name)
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


