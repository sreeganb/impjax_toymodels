"""B. subtilis pyruvate dehydrogenase E2 (ODP2_BACSU) + E3 (DLDH1_BACSU), from
crosslinking-MS data in mzIdentML (PRIDE PXD035508) and AlphaFold models.

This is Arthur Zalevsky's IMP tutorial system
(examples/mzIdentML_tutorial/modeling/modeling.py), rebuilt identically so
the same posterior can be sampled by IMP's replica exchange and by the
BlackJAX samplers of this package. Everything that defines the posterior is
his, parameter for parameter:

  representation  topology.txt: E3 is one rigid body (AF-P21880, residues
                  1-470); E2 is three rigid bodies -- lipoyl domain 1-77,
                  peripheral subunit-binding domain 141-178, catalytic domain
                  219-442 (AF-P21883) -- joined by two flexible linkers
                  (78-140, 179-218) as 10-residue beads. Resolutions 1 and 10.
  degrees of      BuildSystem.execute_macro(max_rb_trans=4, max_rb_rot=0.3,
  freedom         max_bead_trans=4, ...); E3 is then held FIXED
                  (dof.disable_movers), so it defines the frame and E2's three
                  domains + 11 beads move around it.
  start           shuffle_configuration(max_translation=50, cutoff=5,
                  niterations=100), E3 excluded.
  restraints      ConnectivityRestraint(scale=2) per molecule;
                  ExcludedVolumeSphere(resolution=10);
                  CrossLinkingMassSpectrometryRestraint over the 77 PXD035508
                  residue pairs (length 25, slope 0.01, resolution 10, SDA),
                  with psi and sigma SAMPLED (set_*_is_sampled(True)) under
                  PMI's own priors: UniformPrior on sigma [0.01, 100], and
                  UniformPrior [0.01, 0.49] + Jeffreys 1/psi on psi.

Sampled state: 3 rigid bodies (21 numbers) + 11 beads (33) + 2 nuisances
(sigma, psi) = 56 parameters, 53 degrees of freedom.

There is no reference complex structure: the AlphaFold models are two
separate monomers, so there is nothing to measure an RMSD to. Samplers are
compared the way Arthur's analysis judges models -- score, crosslink
satisfaction, nuisance posteriors, and clustering of good-scoring models.

Satisfies the examples/harness/system_registry.py protocol (PROTEINS,
DATA_DIR, DEFAULT_DISTANCE_CSV, build_system, build_split, domains_for), so
`harness/run_sampling_comparison.py --system pdh_system` also works.
"""

import os
from typing import List, Tuple

import IMP
import IMP.atom
import IMP.core
import IMP.isd
import IMP.pmi.dof
import IMP.pmi.macros
import IMP.pmi.restraints.crosslinking
import IMP.pmi.restraints.stereochemistry
import IMP.pmi.tools
import IMP.pmi.topology
import ihm.cross_linkers

import crosslinks
from impjax_toymodels.system_info import BuiltSystem

HERE = os.path.dirname(os.path.abspath(__file__))

#: The inputs are Arthur's, used in place (not copied) so both examples are
#: guaranteed to model the same data. `data_dir=` overrides it.
DATA_DIR = os.path.normpath(os.path.join(HERE, os.pardir, "mzIdentML_tutorial"))

#: Molecule names, in topology order.
PROTEINS = ("DLDH1_BACSU", "ODP2_BACSU")

#: FASTA file of each molecule, relative to the data folder.
FASTA_FILES = {"DLDH1_BACSU": "DLDH1_BACSU.fasta", "ODP2_BACSU": "ODP2_BACSU.fasta"}

#: The molecule held fixed, as in Arthur's script.
FIXED_MOLECULES = ("DLDH1_BACSU",)

#: The two systems Arthur ran (see README):
#:   "tutorial"      modeling.py: connectivity + excluded volume + crosslinks
#:   "jax_notebook"  imp_mzidentml_jax.ipynb, his JAX-vs-C++ benchmark: the
#:                   connectivity and excluded-volume restraints are commented
#:                   out, leaving crosslinks + PMI's psi/sigma priors (same
#:                   representation, DOFs, fixed E3 and shuffle).
VARIANTS = ("tutorial", "jax_notebook")

#: No harmonic distance-restraint file: this system's data are crosslinks.
DEFAULT_DISTANCE_CSV = None

#: Rigid-body residue ranges, from topology.txt (used only for labelling).
_DOMAINS = {
    "DLDH1_BACSU": [(1, 470)],
    "ODP2_BACSU": [(1, 77), (141, 178), (219, 442)],
}


def domains_for(protein: str, data_dir: str = None) -> List[Tuple[int, int]]:
    """Residue ranges that are rigid bodies in topology.txt."""
    return list(_DOMAINS[protein])


def _data_folder(data_dir: str = None) -> str:
    return os.path.join(data_dir or DATA_DIR, "data")


def _build(data_dir: str = None, shuffle: bool = True, topology: str = "topology.txt",
           fixed_psi: float = None, variant: str = "tutorial"):
    """Build representation, DOFs and every restraint, following modeling.py.

    variant : "tutorial" or "jax_notebook" (see VARIANTS).

    fixed_psi : None (Arthur's setup: psi sampled) or a value to hold psi at,
        unsampled -- a departure from his protocol, for testing whether the
        psi -> 0.5 plateau is what leaves the between-domain crosslinks
        unsatisfied (see README).

    Returns (built, restraint objects by role, output_objects).
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")
    data = _data_folder(data_dir)
    model = IMP.Model()
    reader = IMP.pmi.topology.TopologyReader(os.path.join(data, topology),
                                             pdb_dir=data, fasta_dir=data)
    build = IMP.pmi.macros.BuildSystem(model, name="Modeling of 9A5H")
    build.add_state(reader)
    root_hier, dof = build.execute_macro(max_rb_trans=4.0, max_rb_rot=0.3, max_bead_trans=4.0,
                                         max_srb_trans=4.0, max_srb_rot=0.3)

    fixed_particles = []
    for molecule in FIXED_MOLECULES:
        fixed_particles += IMP.atom.Selection(root_hier, molecule=molecule).get_selected_particles()
    _, fixed_rigid_bodies = dof.disable_movers(
        fixed_particles, [IMP.core.RigidBodyMover, IMP.pmi.TransformMover])

    if shuffle:
        IMP.pmi.tools.shuffle_configuration(root_hier, excluded_rigid_bodies=fixed_rigid_bodies,
                                            max_translation=50, verbose=False, cutoff=5.0,
                                            niterations=100)

    connectivity, excluded_volume = [], None
    if variant == "tutorial":
        for molecule in IMP.pmi.tools.get_molecules(root_hier):
            restraint = IMP.pmi.restraints.stereochemistry.ConnectivityRestraint(
                molecule, scale=2.0, label=molecule.get_name())
            restraint.add_to_model()
            connectivity.append(restraint)

        excluded_volume = IMP.pmi.restraints.stereochemistry.ExcludedVolumeSphere(
            included_objects=root_hier, resolution=10)
        excluded_volume.add_to_model()

    _, database = crosslinks.load_database(data, FASTA_FILES)
    crosslink = IMP.pmi.restraints.crosslinking.CrossLinkingMassSpectrometryRestraint(
        root_hier=root_hier, database=database, length=25.0, slope=0.01, resolution=10.0,
        label=crosslinks.PRIDE_ID, linker=ihm.cross_linkers.sda, weight=1.0)
    # As in modeling.py. Note that PMI creates the nuisances inside the
    # constructor, so these two calls do not change anything by then --
    # psi and sigma are sampled either way (PMI's default).
    crosslink.set_psi_is_sampled(True)
    crosslink.set_sigma_is_sampled(True)
    crosslink.add_to_model()
    if fixed_psi is not None:
        # Hence fixing psi must un-flag the nuisance itself (for BlackJAX,
        # nuisances.discover) and PMI's record of it (so no IMP mover is made).
        for name, (psi_particle, step, _) in list(crosslink.psi_dictionary.items()):
            IMP.isd.Scale(psi_particle).set_scale(fixed_psi)
            IMP.isd.Nuisance(psi_particle).set_nuisance_is_optimized(False)
            crosslink.psi_dictionary[name] = (psi_particle, step, False)
    dof.get_nuisances_from_restraint(crosslink)

    # PMI topology Molecules, keyed (name, copy index) like the other systems.
    molecules = {(name, copy): molecule
                 for name, copies in build.get_molecules()[0].items()
                 for copy, molecule in enumerate(copies)}
    built = BuiltSystem(model=model, system=build.system, state=build.system.states[0],
                        root_hier=root_hier,
                        dof=dof, molecules=molecules, fixed_rigid_bodies=fixed_rigid_bodies)
    output_objects = connectivity + [r for r in (excluded_volume, crosslink) if r is not None]
    roles = {"connectivity": connectivity, "excluded_volume": excluded_volume, "crosslink": crosslink}
    return built, roles, output_objects


def build_system(copy_number: int = 1, data_dir: str = None, shuffle: bool = True,
                 distance_csv=None, topology: str = "topology.txt", fixed_psi: float = None,
                 variant: str = "tutorial"):
    """The system with ONE scoring function over every restraint in the model.

    That function is IMP.pmi.tools.get_restraint_set(model) -- exactly what
    ReplicaExchange's Monte Carlo scores, including PMI's psi/sigma priors,
    which live in their own restraint sets beside the crosslink data.

    Returns (built, score_function, output_objects).
    """
    _check_harness_args(copy_number, distance_csv)
    built, _, output_objects = _build(data_dir, shuffle, topology, fixed_psi, variant)
    score_function = IMP.core.RestraintsScoringFunction(
        [IMP.pmi.tools.get_restraint_set(built.model)])
    score_function.evaluate(False)
    return built, score_function, output_objects


def build_split(copy_number: int = 1, data_dir: str = None, shuffle: bool = True,
                distance_csv=None, topology: str = "topology.txt", fixed_psi: float = None,
                variant: str = "tutorial"):
    """The same system with its restraints split for tempered SMC.

    Likelihood (tempered): the crosslink *data* term only (-sum log p_i over
    the 77 crosslinks) -- the one term that discriminates between
    arrangements of the domains.
    Prior (untempered): connectivity, excluded volume, and PMI's priors on
    psi and sigma. These hold at full strength at every temperature, so
    every SMC particle stays a connected, non-overlapping chain with
    plausible nuisances while only the data are annealed in.

    For variant "jax_notebook" the prior is only PMI's psi/sigma priors:
    nothing structural, so the SMC runner's bounding box is what keeps it
    proper.

    Together the two are exactly build_system's single function (the
    disjointness is checked in test_pdh_system.py), so the tempered posterior
    at lambda = 1 is the one ReplicaExchange samples.

    Returns (built, likelihood_sf, prior_sf, output_objects).
    """
    _check_harness_args(copy_number, distance_csv)
    built, roles, output_objects = _build(data_dir, shuffle, topology, fixed_psi, variant)
    crosslink = roles["crosslink"]
    data_set = crosslink.get_restraint()  # the "_Data" set: LogWrapper over the crosslinks
    structural = [r.get_restraint() for r in roles["connectivity"]]
    if roles["excluded_volume"] is not None:
        structural.append(roles["excluded_volume"].get_restraint())
    prior_sets = structural + [rs for rs in crosslink.restraint_sets if rs is not data_set]
    likelihood_sf = IMP.core.RestraintsScoringFunction([data_set])
    prior_sf = IMP.core.RestraintsScoringFunction(prior_sets)
    likelihood_sf.evaluate(False)
    prior_sf.evaluate(False)
    return built, likelihood_sf, prior_sf, output_objects


def _check_harness_args(copy_number: int, distance_csv) -> None:
    """Reject harness options that do not apply to this system."""
    if copy_number != 1:
        raise ValueError("pdh_system models one copy of E2 and E3 (copy_number must be 1)")
    if distance_csv not in (None, False):
        raise ValueError("pdh_system is restrained by crosslinks, not a distance CSV")
