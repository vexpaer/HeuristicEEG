"""Document the two menus in source order. Only record verifiable graph inputs."""

from ..rounds.programs import INCUMBENT, needs
from .evaluate import FOLLOWUP

EARLY = {
    "original": ("Original", "R1", "Signed responses from the initial signal library"),
    "revised": (
        "Revised",
        "R2",
        "Add mirror, onset and polarity features with gated expressions",
    ),
    "integrated": (
        "Integrated",
        "R3",
        "Add central spectral profiles, curvature and phase links",
    ),
    "motor": (
        "Motor-focused",
        "R3",
        "Restrict the integrated library to motor-oriented features",
    ),
}
HEADS = {
    "contrast": "project three contrasts onto four classes",
    "route": "choose family then specialist sign",
    "density": "score class centers with axis-specific scales",
}
# Names and ordering refer to programs.build. Stage is a design grouping,
# not a claim that a winner was selected after each step.
LATE = {
    INCUMBENT: (
        "Carryover",
        "reference",
        "Original selected program reused without refitting",
    ),
    "r4_background": (
        "R4",
        "background",
        "Whiten cue responses against later within-epoch covariance",
    ),
    "r5_jumps": (
        "R5",
        "steps",
        "Find coherent multiscale voltage steps and align topographies",
    ),
    "r6_motor": (
        "R6",
        "motor",
        "Add central spectral sequences, relative suppression and covariance",
    ),
    "central": (
        "R6",
        "control",
        "Restrict to rhythm operators from the central 21 channels",
    ),
    **{
        f"r7_pulses_{d}": (
            "R7",
            "pulses",
            "Align peak waveforms and compare opposite excursions",
        )
        for d in (12, 24, 40)
    },
    "edges": ("R8", "specialist", "Only jump and pulse views"),
    "potentials": ("R8", "specialist", "Only potential and evoked-response views"),
    "rhythms": ("R8", "specialist", "Only the rhythm source group"),
    "joint": (
        "R8",
        "agreement",
        "One joint response profile per class across specialists",
    ),
    "mixture": (
        "R8",
        "agreement",
        "Marginalize quiet and strong joint response profiles",
    ),
    "blend_joint": (
        "R8",
        "blend",
        "Combine the 24-term pulse rule with the single profile",
    ),
    "blend_mixture": (
        "R8",
        "blend",
        "Combine the 24-term pulse rule with the two profiles",
    ),
    "r9_mean": (
        "R9",
        "stability",
        "Average eight graphs withholding different views within each group",
    ),
    "r9_repeat": (
        "R9",
        "stability",
        "Retain signed recurring terms from the same panels and refit",
    ),
    "r9_fused": (
        "R9",
        "blend",
        "Combine the averaged rule and two-state agreement scores",
    ),
}


def graph_inputs(graph, graphs):
    if graph["decoder"] == "blend":
        children = [graph["first"], graph["second"]]
    elif graph["decoder"] == "agreement":
        children = graph["groups"]
    else:
        return []
    result = []
    for child in children:
        matches = [key for key, value in graphs.items() if value == child]
        assert len(matches) == 1
        result.append("continuation:" + matches[0])
    return result


def records(frozen, graphs, weights):
    rows = []
    for menu in ("early", "continuation"):
        for position, name in enumerate(frozen[menu], 1):
            graph = graphs[name]
            alias = menu == "continuation" and name == INCUMBENT
            uid = f"{menu}:{name}"
            parents = graph_inputs(graph, graphs)
            dep = "component" if parents else ""
            if menu == "early":
                key, depth, head = name.split("_")
                stage, rnd, detail = EARLY[key]
                branch = key
                detail += f", {int(depth)} terms per axis, " + HEADS[head]
                origin = dict(
                    original="",
                    revised="Original",
                    integrated="Revised",
                    motor="Integrated",
                )[key]
            else:
                stage, branch, detail = LATE[name]
                rnd = "" if alias else stage
                if alias:
                    parents = ["early:" + INCUMBENT]
                    dep = "same_program"
                elif "axes" in graph and stage != "R9":
                    detail += f", {len(graph['axes'][0]['terms'])} terms per axis"
                origin = {
                    "R4": "Integrated",
                    "R5": "R4",
                    "R6": "R5",
                    "R7": "R6",
                    "R8": "R7",
                    "R9": "R7",
                }.get(stage, "")
                if name == "central":
                    origin = "R6"
            ids = needs(graph)
            axes = graph.get("axes", [])
            counts = [len(h["terms"]) for h in axes]
            rows.append(
                dict(
                    candidate_id=uid,
                    program_id=name,
                    menu=menu,
                    menu_position=position,
                    stage=stage,
                    round=rnd,
                    branch=branch,
                    program_name=name,
                    is_carryover=int(alias),
                    canonical_candidate_id=parents[0] if alias else uid,
                    parent_id="|".join(parents),
                    parent_relation=dep,
                    feature_library_from=origin,
                    heuristic_change=detail,
                    is_incumbent=int(
                        (menu, name)
                        in {("early", INCUMBENT), ("continuation", FOLLOWUP)}
                    ),
                    decoder=graph["decoder"],
                    terms_per_axis="|".join(map(str, counts)),
                    n_views=len(ids),
                    view_coefficient_bytes=sum(weights[k].nbytes for k in ids),
                    program_sha256=frozen["program_sha256"][name],
                )
            )
    assert len(rows) == 51 and set(LATE) == set(frozen["continuation"])
    return rows
