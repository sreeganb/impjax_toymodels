"""PMI-format (v2) stat files for BlackJAX runs, readable by IMP's own analysis.

IMP.pmi.macros.ReplicaExchange writes `stat.<replica>.out` beside
`rmfs/<replica>.rmf3`, and the IMP analysis tools that users already run
(PMI_analysis's AnalysisTrajectories, IMP.pmi.macros.AnalysisReplicaExchange,
imp-sampcon's model selection) read exactly that: one header line mapping
field indexes to names, then one dict per saved frame. This module writes the
same file, through IMP.pmi.output.Output itself, for frames produced by a
BlackJAX sampler -- so a BlackJAX run can be analysed by the *identical*
pipeline as a replica-exchange run of the same system, with no conversion.

Fields per frame, matching ReplicaExchange:

  every key the system's PMI output objects report (restraint scores,
      crosslink distances, psi/sigma values, ...), evaluated by IMP on the CPU
  Total_Score          IMP.pmi.io.TotalScoreOutput -- CPU evaluate(False) of
                       the model's full restraint set, as ReplicaExchange adds
  MonteCarlo_Nframe    the saved frame's sampler step; PMI_analysis sorts
                       frames on this field (it is the first score field)
  rmf_file, rmf_frame_index   where that frame's coordinates live
  BlackJAX_*           sampler-specific extras (log-posterior, SMC lambda...)

Scores in these files are IMP's CPU scores, never the JAX ones: the same
yardstick ReplicaExchange uses, so the two are directly comparable (and IMP's
JAX excluded-volume constant offset never reaches an analysis).

CPU-only by design: like gpu_io.py, this receives states already staged into
the live IMP model on the host and never touches device arrays.
"""

import logging
from typing import Dict, Sequence

import IMP
import IMP.pmi.output
import IMP.pmi.tools

logger = logging.getLogger(__name__)


class _TotalScoreOutput:
    """PMI output object reporting the CPU score of the model's restraint set.

    IMP develop (since commit 12c1526a5b) changed `IMP.pmi.io.TotalScoreOutput`
    to take an internal `_TotalScoreObject` with a `.score` attribute instead
    of an `IMP.Model`. Evaluating `IMP.pmi.tools.get_restraint_set(model)`
    directly keeps `PmiStatWriter` compatible across both older and newer IMP.
    """

    def __init__(self, model):
        self.model = model

    def get_output(self) -> Dict[str, str]:
        restraint_set = IMP.pmi.tools.get_restraint_set(self.model)
        return {"Total_Score": str(restraint_set.evaluate(False))}


class _SamplerInfo:
    """A PMI output object reporting the sampler's own per-frame bookkeeping.

    PMI's Output requires every field to exist when the header is written, so
    the extra field names are fixed at construction and each is reset per
    frame via `set`.
    """

    def __init__(self, extra_fields: Sequence[str]):
        self.nframe = 0
        self.values: Dict[str, str] = {name: "None" for name in extra_fields}

    def set(self, nframe: int, extras: Dict[str, float]) -> None:
        self.nframe = int(nframe)
        for name, value in extras.items():
            if name not in self.values:
                raise KeyError(f"stat field {name!r} was not declared when the stat file was opened")
            self.values[name] = str(value)

    def get_output(self) -> Dict[str, str]:
        output = {"MonteCarlo_Nframe": str(self.nframe)}
        output.update(self.values)
        return output


class PmiStatWriter:
    """One PMI v2 stat file, written frame by frame alongside an RMF3.

    Parameters
    ----------
    stat_path : output path, conventionally `<run>/output/stat.<i>.out`.
    output_objects : the system's PMI restraint/output objects -- the same
        list an IMP user hands ReplicaExchange(output_objects=...).
    model : the IMP.Model, for the Total_Score entry.
    rmf_label : value recorded in the `rmf_file` field for every frame
        (ReplicaExchange records the path it wrote, relative to where it ran).
    extra_fields : names of sampler-specific fields to add, each given a
        value per frame through `write(..., **extras)`. BlackJAX_LogPosterior
        is always declared (gpu_io.TrajectoryWriter fills it for every frame).
    """

    def __init__(self, stat_path: str, output_objects, model, rmf_label: str,
                 extra_fields: Sequence[str] = ()):
        self.stat_path = stat_path
        self.rmf_label = rmf_label
        self.model = model
        self.n_frames = 0
        fields = ("BlackJAX_LogPosterior",) + tuple(f for f in extra_fields if f != "BlackJAX_LogPosterior")
        self._info = _SamplerInfo(fields)
        self._output = IMP.pmi.output.Output()
        objects = list(output_objects) + [_TotalScoreOutput(model), self._info]
        self._output.init_stat2(stat_path, objects, extralabels=["rmf_file", "rmf_frame_index"])
        logger.info("Opened PMI stat file %s (%d output objects)", stat_path, len(objects))

    def write(self, rmf_frame_index: int, nframe: int, **extras: float) -> None:
        """Append one line for the model's *current* state.

        The caller has already staged the state into the live IMP model
        (state_sync.apply). `model.update()` runs the score states first, as
        ReplicaExchange does, so every output object sees a consistent model.
        """
        self.model.update()
        self._info.set(nframe, extras)
        self._output.set_output_entry("rmf_file", self.rmf_label)
        self._output.set_output_entry("rmf_frame_index", int(rmf_frame_index))
        self._output.write_stat2(self.stat_path)
        self.n_frames += 1
