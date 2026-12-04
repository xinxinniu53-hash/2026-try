from __future__ import annotations

from collections import Counter
from copy import deepcopy
import logging
import traceback
from typing import Optional

from rdkit import Chem

from rjt_rl.rjt.assemble_mol import NodeMap, decode_mol
from rjt_rl.rjt.chemutils import get_clique_mapping, set_atommap
from rjt_rl.rjt.consts import MAX_NB
from rjt_rl.rjt.mol_tree import MolTree
from rjt_rl.rjt.mol_tree_node import MolTreeNode
from rjt_rl.rjt.vocab import Vocab
from rjt_rl.utils.mol_utils import standardize, uncharge

from .actions import Action2
from .symmetry_constraints import graph_automorphisms, map_retained_atoms, validate_triamine

logger = logging.getLogger(__name__)


def _mol_to_smiles(mol: Chem.Mol) -> str:
    mol = Chem.Mol(mol)
    set_atommap(mol)
    result: str = Chem.MolToSmiles(mol)
    return result


class MolTreeBuilder:
    def __init__(
        self,
        vocab: Vocab,
        standardize_mol: bool = False,
        neutralize_mol: bool = False,
        triamine_symmetry: bool = False,
    ):
        self.vocab = vocab
        self.action = Action2(vocab)
        self.strict_site_match = False
        self.show_decode_error = False

        self.standardize_mol = standardize_mol
        self.neutralize_mol = neutralize_mol
        self.triamine_symmetry = triamine_symmetry
        if triamine_symmetry and (standardize_mol or neutralize_mol):
            raise ValueError("Triamine symmetry requires atom-preserving decoding without standardization or neutralization")

    def get_target_node(self, action: list[int], mol_tree: MolTree) -> MolTreeNode:
        node_x_nid = self.action.target_node(action)
        return mol_tree.nodes[node_x_nid]

    def get_word_sizes(self, action: list[int], mol_tree: MolTree) -> tuple[int, int]:
        node_x = self.get_target_node(action, mol_tree)
        sz_x = node_x.size()
        assert sz_x == self.vocab.get_word_size(node_x.safe_wid)

        wid = self.action.add_node(action)
        sz_y = self.vocab.get_word_size(wid)
        return sz_x, sz_y

    def check_word_sizes(self, action: list[int], mol_tree: MolTree) -> bool:
        sz_x, sz_y = self.get_word_sizes(action, mol_tree)
        if sz_x == 1 and sz_y == 1:
            return False

        return True

    def add_node(self, action: list[int], mol_tree: MolTree) -> bool:
        node_x_nid = self.action.target_node(action)

        node_x = mol_tree.nodes[node_x_nid]
        wid = self.action.add_node(action)
        wid_smi = self.vocab.get_smiles(wid)
        node_y = MolTreeNode(smiles=wid_smi)
        node_y.wid = wid
        node_y.valence = self.vocab.get_valence(wid)

        new_nid = max([i.safe_nid for i in mol_tree.nodes]) + 1
        node_y.nid = new_nid

        sz_x = node_x.size()
        sz_y = node_y.size()

        if sz_x == 1 and sz_y == 1:
            logger.warning("connect singleton-singleton nodes")
            return False

        if sz_x == 1 and sz_y > 2:
            logger.debug("connect singleton-ring nodes")
        if sz_x > 2 and sz_y == 1:
            logger.debug("connect ring-singleton nodes")

        is1 = self.action.site_info1(action, sz_x)
        is2 = self.action.site_info2(action, sz_y)

        try:
            node_x.neighbors.append(node_y)
            node_y.neighbors.append(node_x)
            mol_tree.nodes.append(node_y)

            if sz_x <= 2 and sz_y <= 2:
                node_x.node_slots[node_y.safe_nid] = 0
                node_y.node_slots[node_x.safe_nid] = 0
            elif sz_x > 2 and sz_y > 2:
                node_x.node_slots[node_y.safe_nid] = is1
                node_y.node_slots[node_x.safe_nid] = is2
            elif sz_x <= 2:
                node_x.node_slots[node_y.safe_nid] = 0
                node_y.node_slots[node_x.safe_nid] = is2[0]
            elif sz_y <= 2:
                node_x.node_slots[node_y.safe_nid] = is1[0]
                node_y.node_slots[node_x.safe_nid] = 0

        except Exception as e:
            logger.error(f"add_node failed: {e}")
            traceback.print_exc()
            return False

        return True

    def add_node_and_decode(
        self, action: list[int], mol_tree: MolTree
    ) -> Optional[tuple[Optional[Chem.Mol], Optional[NodeMap]]]:
        if not self.add_node(action, mol_tree):
            return None
        return self.decode_mol_tree(mol_tree)

    @staticmethod
    def _pin_attachment(parent: MolTreeNode, child: MolTreeNode, pairs: tuple[tuple[int, int], ...]) -> None:
        if not hasattr(parent, "fixed_atom_slots"):
            parent.fixed_atom_slots = {}
        parent.fixed_atom_slots[child.safe_nid] = pairs
        child.fixed_atom_slots[parent.safe_nid] = tuple((j, i) for i, j in pairs)

    def prepare_symmetric_tree(self, tree: MolTree, source: Chem.Mol) -> tuple[Chem.Mol, NodeMap]:
        """Pin the seed cliques to the input graph before the first RL edit."""
        validate_triamine(source)
        clique_maps = {
            n.safe_nid: get_clique_mapping(tree.mol, n.clique, n.mol) for n in tree.nodes
        }
        for parent in tree.nodes:
            for child in parent.neighbors:
                if child.safe_nid in parent.fixed_atom_slots:
                    continue
                a, b = clique_maps[parent.safe_nid], clique_maps[child.safe_nid]
                self._pin_attachment(parent, child, tuple((a[i], b[i]) for i in sorted(a.keys() & b.keys())))
        mol, node_map = self.decode_mol_tree(tree)
        if mol is None or node_map is None or _mol_to_smiles(mol) != _mol_to_smiles(source):
            raise ValueError("RJT could not round-trip trainer.init_smiles with its input graph intact")
        validate_triamine(mol)
        return mol, node_map

    @staticmethod
    def _set_projected_slots(parent: MolTreeNode, child: MolTreeNode, pairs: tuple[tuple[int, int], ...]) -> None:
        """Expose the actual attachment to the existing policy's site encoder."""
        (a, b), *rest = pairs
        if rest:
            c, d = rest[0]
            left = parent.mol.GetBondBetweenAtoms(a, c)
            right = child.mol.GetBondBetweenAtoms(b, d)
            if left is None or right is None:
                raise ValueError("Projected ring fusion cannot be represented by an RJT bond slot")
            direction = 1 if (left.GetBeginAtomIdx() == a) == (right.GetBeginAtomIdx() == b) else -1
            parent_slot, child_slot = (left.GetIdx(), direction), (right.GetIdx(), direction)
        elif parent.is_ring() and child.is_ring():
            parent_slot, child_slot = (a, 0), (b, 0)
        else:
            parent_slot, child_slot = a, b
        parent.node_slots[child.safe_nid] = parent_slot
        child.node_slots[parent.safe_nid] = child_slot

    def add_symmetric_nodes(
        self, action: list[int], tree: MolTree, before: Chem.Mol, old_map: NodeMap, max_nodes: int,
    ) -> Optional[tuple[MolTree, Chem.Mol, NodeMap]]:
        """Interpret the RJT action once, then apply its full site orbit atomically."""
        try:
            protected, mappings = validate_triamine(before)
            probe = deepcopy(tree)
            decoded = self.add_node_and_decode(action, probe)
            if decoded is None or decoded[0] is None or decoded[1] is None:
                return None
            probe_mol, probe_map = decoded
            inverse = {new: old for old, new in map_retained_atoms(before, probe_mol, old_map, probe_map).items()}
            word = probe.nodes[-1]
            shared = sorted((local, inverse[i]) for local, i in probe_map[word.safe_nid].items() if i in inverse)
            if len(shared) not in (1, 2) or len(shared) == word.size():
                raise ValueError("Expected an attachment that adds atoms at one atom or one bond")
            if any(atom.GetIsotope() or atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
                   for atom in word.mol.GetAtoms()) or any(
                bond.GetStereo() != Chem.BondStereo.STEREONONE for bond in word.mol.GetBonds()
            ):
                raise ValueError("RJT decoding cannot preserve isotope or stereochemistry on this fragment")
            child_locals, source_atoms = zip(*shared)
            projections = self._project_sites(source_atoms, child_locals, word, mappings)
            if any(set(site) & set(protected) for site in projections):
                raise ValueError("This action touches a protected primary amine nitrogen")
            if len(tree.nodes) + len(projections) > max_nodes:
                raise ValueError("The full symmetric action would exceed the node limit")

            candidate = deepcopy(tree)
            self._attach_projected_nodes(action, candidate, old_map, child_locals, projections)
            mol, node_map = self.decode_mol_tree(candidate)
            if mol is None or node_map is None:
                return None
            retained = map_retained_atoms(before, mol, old_map, node_map)
            expected_size = before.GetNumAtoms() + len(projections) * (word.size() - len(shared))
            if mol.GetNumAtoms() != expected_size:
                raise ValueError("Decoding did not attach all fragment copies")
            new_protected, _ = validate_triamine(mol)
            if set(new_protected) != {retained[i] for i in protected}:
                raise ValueError("Decoding changed a protected primary amine group")
            return candidate, mol, node_map
        except (IndexError, KeyError, RuntimeError, ValueError) as exc:
            logger.info("Symmetric RJT action rolled back: %s", exc)
            return None

    @staticmethod
    def _project_sites(source_atoms, child_locals, word, mappings) -> list[tuple[int, ...]]:
        # Sites are unordered, but fusing a ring to a bond has an orientation.
        projected = {frozenset(source_atoms): source_atoms}
        for mapping in mappings:
            site = tuple(mapping[i] for i in source_atoms)
            previous = projected.setdefault(frozenset(site), site)
            if previous != site:
                a, b = child_locals
                if not any(p[a] == b and p[b] == a for p in graph_automorphisms(word.mol)):
                    raise ValueError("Equivalent ring fusions require conflicting orientations at the same bond")
        return list(projected.values())

    def _attach_projected_nodes(self, action, tree, old_map, child_locals, projections) -> None:
        wanted = self.get_target_node(action, tree)
        word_size = self.vocab.get_word_size(self.action.add_node(action))
        local_atoms = [{idx: local for local, idx in old_map[n.safe_nid].items()} for n in tree.nodes]
        parents = []
        for site in projections:
            choices = [i for i, local in enumerate(local_atoms) if all(a in local for a in site)
                       and not (tree.nodes[i].size() == word_size == 1)]
            if not choices:
                raise ValueError("No RJT node covers a projected attachment site")
            parents.append(min(choices, key=lambda i: (tree.nodes[i] is not wanted, i)))
        for i, copies in Counter(parents).items():
            if len(tree.nodes[i].neighbors) + copies > MAX_NB:
                raise ValueError("The full symmetric action would exceed the neighbor limit")

        for site, i in zip(projections, parents):
            projected_action = list(action)
            projected_action[Action2.TARGET_PRED_ID] = i
            if not self.add_node(projected_action, tree):
                raise ValueError("RJT could not add a projected fragment")
            parent, child = tree.nodes[i], tree.nodes[-1]
            pairs = tuple(zip((local_atoms[i][a] for a in site), child_locals))
            self._pin_attachment(parent, child, pairs)
            self._set_projected_slots(parent, child, pairs)
            if parent.depth1 is not None:
                child.depth1 = parent.depth1 + 1

    def decode_mol_tree(
        self, mol_tree: MolTree
    ) -> tuple[Optional[Chem.Mol], Optional[NodeMap]]:
        mol_tree.dump_tree(logger.debug)
        mol: Optional[Chem.Mol]
        nmap: Optional[NodeMap]
        try:
            if self.triamine_symmetry:
                for node in mol_tree.nodes:
                    node.site_used = [0] * node.size()
            mol, nmap = decode_mol(
                mol_tree,
                strict_site_match=self.strict_site_match,
                raise_all=True,
                require_nodemap=True,
            )
            if self.standardize_mol:
                orig_smi = _mol_to_smiles(mol)
                mol = standardize(mol)
                res_smi = _mol_to_smiles(mol)
                if res_smi != orig_smi:
                    logger.info(f"standardized: {orig_smi} ==> {res_smi}")
            if self.neutralize_mol:
                orig_smi = _mol_to_smiles(mol)
                mol = uncharge(mol)
                res_smi = _mol_to_smiles(mol)
                if res_smi != orig_smi:
                    logger.info(f"neutralized: {orig_smi} ==> {res_smi}")

        except Exception as e:
            if self.show_decode_error:
                logger.error("decode_mol_tree failed", exc_info=e)
                mol_tree.dump_tree()
            return None, None
        mol_tree.smiles = Chem.MolToSmiles(mol)

        return mol, nmap

    def dump_failed_action_info(self, action: list[int], mt: MolTree) -> None:
        logger.info(f"Action {self.action.dump_str(action)} failed")
        nodex = self.get_target_node(action, mt)
        logger.info(f"target node: {nodex}")
        mt.dump_tree()
