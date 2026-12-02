import asyncio
import math
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

import agent_functions


async def main():
    # Start the server using the same Python environment as this client.
    server = StdioServerParameters(
        command=sys.executable,
        args=[str(Path(__file__).with_name("rdkit_server.py"))]
    )

    async with Client(server) as client:
        # Show the tools available on the server.
        tools = await client.list_tools()
        print("Available tools:", [tool.name for tool in tools.tools])
        print()

        # Test the original eight properties using ethanol.
        for property_name in [
            "molecular_weight",
            "logP",
            "TPSA",
            "hydrogen_bond_donors",
            "hydrogen_bond_acceptors",
            "rotatable_bonds",
            "rings",
            "aromatic_rings"
        ]:
            result = await client.call_tool(
                "chemical_property",
                {
                    "smiles": "CCO",
                    "property_name": property_name
                }
            )

            print("Property:", property_name)
            print("Tool error:", result.is_error)

            if result.is_error:
                for block in result.content:
                    if block.type == "text":
                        print("Error:", block.text)
            else:
                data = result.structured_content

                if data is not None and "result" in data:
                    value = data["result"]

                    # Display counts as integers.
                    if property_name in [
                        "hydrogen_bond_donors",
                        "hydrogen_bond_acceptors",
                        "rotatable_bonds",
                        "rings",
                        "aromatic_rings"
                    ]:
                        print(f"Result: {int(value)}")
                    else:
                        print(f"Result: {value:.4f}")
                else:
                    print("Unexpected response: no structured result.")

                    for block in result.content:
                        if block.type == "text":
                            print("Response:", block.text)

            print()

        routed_results = await agent_functions.process_requests_mcp(
            [
                {"smiles": "CCO", "property": property_name}
                for property_name in [
                    "molecular_weight",
                    "logP",
                    "TPSA",
                    "hydrogen_bond_donors",
                    "hydrogen_bond_acceptors",
                    "rotatable_bonds",
                    "rings",
                    "aromatic_rings",
                ]
            ],
            client,
        )
        routed_values = {
            property_data["property"]: property_data["value"]
            for _, property_data_list in routed_results
            for property_data in property_data_list
        }
        expected_values = {
            "molecular_weight": 46.069,
            "logP": -0.0014,
            "TPSA": 20.23,
            "hydrogen_bond_donors": 1,
            "hydrogen_bond_acceptors": 1,
            "rotatable_bonds": 0,
            "rings": 0,
            "aromatic_rings": 0,
        }
        assert routed_values.keys() == expected_values.keys()
        assert all(
            math.isclose(
                routed_values[property_name],
                expected_value,
                rel_tol=1e-6,
                abs_tol=1e-6,
            )
            for property_name, expected_value in expected_values.items()
        )
        print("Agent MCP routing: all eight properties passed.")
        print()

        assessment_results = await agent_functions.process_requests_mcp(
            [{"smiles": "CCO", "property": "drug_likeness"}],
            client,
        )
        assessment = assessment_results[0][1][0]["value"]
        assert assessment["drug_like"]
        assert assessment["qed"] is not None
        assert len(assessment["rule_sets"]) == 2
        print("Agent MCP routing: drug-likeness assessment passed.")
        print()

        # Test the four additional tools.
        # OCC is another valid SMILES representation of ethanol.
        for tool_name in [
            "molecular_formula",
            "canonical_smiles",
            "exact_molecular_weight",
            "fraction_csp3"
        ]:
            result = await client.call_tool(
                tool_name,
                {"smiles": "OCC"}
            )

            print("Tool:", tool_name)
            print("Tool error:", result.is_error)

            if result.is_error:
                for block in result.content:
                    if block.type == "text":
                        print("Error:", block.text)
            else:
                data = result.structured_content

                if data is not None and "result" in data:
                    value = data["result"]

                    # Display text directly and numbers to four decimal places.
                    if isinstance(value, str):
                        print("Result:", value)
                    else:
                        print(f"Result: {value:.4f}".rstrip("0").rstrip("."))
                else:
                    print("Unexpected response: no structured result.")

                    for block in result.content:
                        if block.type == "text":
                            print("Response:", block.text)

            print()


if __name__ == "__main__":
    asyncio.run(main())
