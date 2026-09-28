import os
import string
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import IMP
import IMP.atom
import IMP.core
import IMP.pmi.dof
import IMP.pmi.topology

@dataclass
class BuiltSystem:
    def __init__(self, model, system, state, root_hier, dof, molecules, fixed_rigid_bodies=()):
        self.model = model
        self.system = system
        self.state = state
        self.root_hier = root_hier
        self.dof = dof
        self.molecules = molecules
        # Rigid bodies held fixed during sampling -- the IMP.core.RigidBody
        # objects `dof.disable_movers` returns (e.g. a subunit whose position
        # defines the frame). They are left out of the sampled state, so their
        # members stay at the frozen template coordinates in the JAX model.
        self.fixed_rigid_bodies = tuple(fixed_rigid_bodies)
   
    @property
    def molecule_names(self):
        return list({name for (name, copy_index) in self.molecules.keys()})

    def copies_of(self, molecule_name):
        """PMI Molecule objects for every copy of `molecule_name`, in order."""
        return [self.molecules[(molecule_name, i)] for i in range(self.copies_of_molecule(molecule_name))]

    def rigid_bodies_and_beads(self):
        """
        Split all leaves into (ordered rigid bodies, flexible/non-rigid beads).

        First-appearance order is preserved so indices stay stable across
        calls -- the JAX adapter relies on this. Rigid bodies listed in
        `fixed_rigid_bodies` are skipped: they are not sampled.
        """
        seen = {int(rb.get_particle_index()) for rb in self.fixed_rigid_bodies}
        rigid_bodies = []
        beads = []
        for particle in IMP.atom.get_leaves(self.root_hier):
            rb = None
            if IMP.core.RigidMember.get_is_setup(particle):
                rb = IMP.core.RigidMember(particle).get_rigid_body()
            elif IMP.core.NonRigidMember.get_is_setup(particle):
                rb = IMP.core.NonRigidMember(particle).get_rigid_body()
                beads.append(particle)
            else:
                beads.append(particle)
            if rb is not None and int(rb.get_particle_index()) not in seen:
                seen.add(int(rb.get_particle_index()))
                rigid_bodies.append(rb)
        return rigid_bodies, beads

    def describe(self, save_file=False):
        """Print a compact inventory of what was actually built."""
        rigid_bodies, beads = self.rigid_bodies_and_beads()
        print(f"Built system with {len(self.molecule_names)} molecule types")
        for (name, copy_index), mol in sorted(self.molecules.items()):
            n_leaves = len(IMP.core.get_leaves(self.root_hier))
            chain = self.root_hier.get_name()
            print(f"  {name}.{copy_index} chain={chain} beads={n_leaves}")
        print(f"  rigid bodies  : {len(rigid_bodies)}")
        print(f"  flexible beads: {len(beads)}")
        print(f"  movers        : {len(self.dof.get_movers())}")
        # If save_file = true, then save the quaternions of rigid bodies and coordinates of 
        # flexible beads 
        if save_file:
            with open("rigid_bodies_and_beads.txt", "w") as f:
                f.write("Rigid bodies:\n")
                for rb in rigid_bodies:
                    f.write(f"{rb}\n")
                f.write("Flexible beads:\n")
                for bead in beads:
                    f.write(f"{bead}\n")

    def read_in_jax_model(self, theta):
        """
        Write a reduced sampling state back into this IMP system.

        `theta` is the {"quaternions", "translations", "bead_coords"} pytree
        produced/consumed throughout dof_layout.py / state_sync.py -- see
        doc/design.tex Section 2 for its definition. Delegates to
        state_sync.apply, which moves each rigid body via its reference frame
        (rotation + translation) and each flexible bead directly.
        """
        from . import dof_layout, state_sync

        layout = dof_layout.build(self)
        state_sync.apply(theta, layout, self)