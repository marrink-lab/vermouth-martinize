# Copyright 2018 University of Groningen
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Contains unittests for vermouth.processors.merge_chains.
"""

import networkx as nx
import pytest
from vermouth.system import System
from vermouth.molecule import Molecule
from vermouth.forcefield import ForceField
from vermouth.processors.merge_chains import (
    MergeChains
)
from vermouth.tests.datafiles import (
    FF_UNIVERSAL_TEST,
)

@pytest.mark.parametrize('node_data, edge_data, merger, expected', [
    (
            [
                {'chain': 'A', 'resname': 'ALA', 'resid': 1},
                {'chain': 'A', 'resname': 'ALA', 'resid': 2},
                {'chain': 'A', 'resname': 'ALA', 'resid': 3},
                {'chain': 'B', 'resname': 'ALA', 'resid': 1},
                {'chain': 'B', 'resname': 'ALA', 'resid': 2},
                {'chain': 'B', 'resname': 'ALA', 'resid': 3}
            ],
            [(0, 1), (1, 2), (3, 4), (4, 5)],
            {"chains": ["A", "B"], "all_chains": False},
            False
    ),
    (
            [
                {'chain': 'A', 'resname': 'ALA', 'resid': 1},
                {'chain': 'A', 'resname': 'ALA', 'resid': 2},
                {'chain': 'A', 'resname': 'ALA', 'resid': 3},
                {'chain': 'B', 'resname': 'ALA', 'resid': 1},
                {'chain': 'B', 'resname': 'ALA', 'resid': 2},
                {'chain': 'B', 'resname': 'ALA', 'resid': 3}
            ],
            [(0, 1), (1, 2), (3, 4), (4, 5)],
            {"chains": [], "all_chains": True},
            False
    ),
    (
            [
                {'chain': 'A', 'resname': 'ALA', 'resid': 1},
                {'chain': 'A', 'resname': 'ALA', 'resid': 2},
                {'chain': 'A', 'resname': 'ALA', 'resid': 3},
                {'chain': None, 'resname': 'ALA', 'resid': 1},
                {'chain': None, 'resname': 'ALA', 'resid': 2},
                {'chain': None, 'resname': 'ALA', 'resid': 3}
            ],
            [(0, 1), (1, 2), (3, 4), (4, 5)],
            {"chains": [], "all_chains": True},
            True
    ),

])
def test_merge(caplog, node_data, edge_data, merger, expected):
    """
    Tests that the merging works as expected.
    """
    system = System(force_field=ForceField(FF_UNIVERSAL_TEST))
    mol = Molecule(force_field=system.force_field)
    mol.add_nodes_from(enumerate(node_data))
    mol.add_edges_from(edge_data)

    mols = nx.connected_components(mol)
    for nodes in mols:
        system.add_molecule(mol.subgraph(nodes))

    processor = MergeChains(**merger)
    caplog.clear()
    processor.run_system(system)

    if expected:
        assert any(rec.levelname == 'WARNING' for rec in caplog.records)
    else:
        assert caplog.records == []

def test_too_many_args():
    """
    Tests that error is raised when too many arguments are given.
    """
    node_data = [
                {'chain': 'A', 'resname': 'ALA', 'resid': 1},
                {'chain': 'A', 'resname': 'ALA', 'resid': 2},
                {'chain': 'A', 'resname': 'ALA', 'resid': 3},
                {'chain': 'B', 'resname': 'ALA', 'resid': 1},
                {'chain': 'B', 'resname': 'ALA', 'resid': 2},
                {'chain': 'B', 'resname': 'ALA', 'resid': 3}
                ]
    edge_data = [(0, 1), (1, 2), (3, 4), (4, 5)]

    system = System(force_field=ForceField(FF_UNIVERSAL_TEST))
    mol = Molecule(force_field=system.force_field)
    mol.add_nodes_from(enumerate(node_data))
    mol.add_edges_from(edge_data)

    mols = nx.connected_components(mol)
    for nodes in mols:
        system.add_molecule(mol.subgraph(nodes))

    merger = {"chains": ["A", "B"], "all_chains": True}

    processor = MergeChains(**merger)

    with pytest.raises(ValueError):
        processor.run_system(system)


@pytest.mark.parametrize(
    "merger",
    [
        {"chains": ["A", "B"], "all_chains": False},
        {"chains": [], "all_chains": True},
    ],
)
def test_merge_chains_preserves_posres_meta(caplog, merger):
    """
    Tests that MergeChains preserves molecule meta attributes such as position
    restraint force constant definitions (issue #768).
    """
    from io import StringIO
    from vermouth import selectors
    from vermouth.gmx.itp import write_molecule_itp
    from vermouth.processors.apply_posres import ApplyPosres

    system = System(force_field=ForceField(FF_UNIVERSAL_TEST))
    for chain in ("A", "B"):
        mol = Molecule(force_field=system.force_field, nrexcl=1)
        mol.add_nodes_from([
            (0, {'chain': chain, 'resname': 'ALA', 'resid': 1, 'atomname': 'BB',
                 'atype': 'P1', 'charge_group': 1, 'charge': 0.0}),
            (1, {'chain': chain, 'resname': 'ALA', 'resid': 2, 'atomname': 'BB',
                 'atype': 'P1', 'charge_group': 2, 'charge': 0.0}),
        ])
        mol.add_edge(0, 1)
        system.add_molecule(mol)

    ApplyPosres((selectors.select_backbone, 'BB'), 1000).run_system(system)

    caplog.clear()
    MergeChains(**merger).run_system(system)

    assert len(system.molecules) == 1
    merged = system.molecules[0]
    assert merged.meta['define'] == {'POSRES_FC': 1000}
    assert caplog.records == []

    merged.meta['moltype'] = 'protein_0'
    out = StringIO()
    write_molecule_itp(merged, out)
    itp = out.getvalue()
    assert '#define POSRES_FC 1000' in itp
    assert 'POSRES_FC' in itp


def test_merge_chains_merges_meta_and_warns_on_conflict(caplog):
    """
    Tests that distinct meta keys and nested dicts are combined across merged
    molecules and that conflicting values keep the first value with a warning.
    """
    system = System(force_field=ForceField(FF_UNIVERSAL_TEST))
    mol_a = Molecule(
        force_field=system.force_field,
        meta={'define': {'POSRES_FC': 1000, 'ONLY_A': 1}, 'flag_a': True},
    )
    mol_a.add_node(0, chain='A', resname='ALA', resid=1)
    mol_b = Molecule(
        force_field=system.force_field,
        meta={'define': {'POSRES_FC': 500, 'ONLY_B': 2}, 'flag_b': True},
    )
    mol_b.add_node(0, chain='B', resname='ALA', resid=1)
    system.add_molecule(mol_a)
    system.add_molecule(mol_b)

    caplog.clear()
    MergeChains(chains=['A', 'B'], all_chains=False).run_system(system)

    assert len(system.molecules) == 1
    merged = system.molecules[0]
    assert merged.meta == {
        'define': {'POSRES_FC': 1000, 'ONLY_A': 1, 'ONLY_B': 2},
        'flag_a': True,
        'flag_b': True,
    }
    assert any(rec.levelname == 'WARNING' for rec in caplog.records)
    # Mutating merged.meta must not alias the original molecule meta dicts.
    merged.meta['define']['EXTRA'] = 99
    assert 'EXTRA' not in mol_a.meta['define']

