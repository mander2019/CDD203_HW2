import sys
from pathlib import Path

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import rdMolDescriptors


project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from agent_functions import assess_drug_likeness, get_property_rdkit


mcp = MCPServer("RDKit Tools")


@mcp.tool()
def molecular_weight(smiles: str) -> float:
    """Calculate molecular weight in g/mol from a valid SMILES string."""
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ToolError(
            "Invalid SMILES. Please provide a valid SMILES string."
        )

    return float(Descriptors.MolWt(mol))


@mcp.tool()
def chemical_property(smiles: str, property_name: str) -> float:
    """Calculate one supported chemical property for a SMILES string."""
    value = get_property_rdkit(smiles, property_name)

    if value is None:
        raise ToolError(
            "Invalid SMILES or unsupported property."
        )

    return float(value)


@mcp.tool()
def drug_likeness(smiles: str) -> dict[str, object]:
    """Evaluate drug-likeness rules and QED for a valid SMILES string."""
    assessment = assess_drug_likeness(smiles)

    if assessment is None:
        raise ToolError("Invalid SMILES. Please provide a valid SMILES string.")

    return assessment


@mcp.tool()
def molecular_formula(smiles: str) -> str:
    """Return the molecular formula of a valid SMILES string."""
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ToolError("Invalid SMILES. Please provide a valid SMILES string.")

    return rdMolDescriptors.CalcMolFormula(mol)


@mcp.tool()
def canonical_smiles(smiles: str) -> str:
    """Return canonical isomeric SMILES, not full chemical standardization."""
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ToolError("Invalid SMILES. Please provide a valid SMILES string.")

    return Chem.MolToSmiles(
        mol,
        canonical=True,
        isomericSmiles=True
    )


@mcp.tool()
def exact_molecular_weight(smiles: str) -> float:
    """Return the exact molecular weight calculated by RDKit."""
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ToolError("Invalid SMILES. Please provide a valid SMILES string.")

    return float(rdMolDescriptors.CalcExactMolWt(mol))


@mcp.tool()
def fraction_csp3(smiles: str) -> float:
    """Return the fraction of carbon atoms that are sp3 hybridized."""
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ToolError("Invalid SMILES. Please provide a valid SMILES string.")

    if not any(atom.GetAtomicNum() == 6 for atom in mol.GetAtoms()):
        raise ToolError(
            "The sp3 carbon fraction is undefined for a molecule with no carbon atoms."
        )

    return float(rdMolDescriptors.CalcFractionCSP3(mol))

if __name__ == "__main__":
    mcp.run(transport="stdio")
