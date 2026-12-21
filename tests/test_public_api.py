"""Tests for the package-level API: optimize_reduced and station_plan."""

import pytest

import pycaalp

ASSEMBLY_1_JSON = "data/assembly_1/assembly_1_2_tech_parts.json"


@pytest.fixture(scope="module")
def digraph():
    return pycaalp.create_assembly_digraph(
        file_name=ASSEMBLY_1_JSON, w_tech=1.0, w_hand=0.0, w_tol=0.0, w_mass=0.0
    )


def test_reduced_is_valid_and_bounded_by_full(digraph):
    args = {"num_phases": 2, "w_balanced": 0.5, "full_result_output": True}
    full, _ = pycaalp.optimize(assembly_digraph=digraph, **args)
    reduced, best_path = pycaalp.optimize_reduced(
        assembly_digraph=digraph, subgraph_percentage=3, **args
    )
    assert reduced["objective"] >= full["objective"] - 1e-6
    operations = [op for phase in best_path for op in phase]
    assert sorted(operations) == sorted(digraph.graph.edges())


def test_reduced_is_deterministic_and_restores_num_phases(digraph):
    args = {"num_phases": 5, "w_balanced": 0.5}
    first = pycaalp.optimize_reduced(assembly_digraph=digraph, **args)
    second = pycaalp.optimize_reduced(assembly_digraph=digraph, **args)
    assert first == second
    assert digraph.num_phases == 3


def test_objective_terms_add_up(digraph):
    lam = 0.3
    result, _ = pycaalp.optimize_reduced(
        assembly_digraph=digraph, w_balanced=lam, full_result_output=True
    )
    c_eng = sum(result["digraph_weights"].values())
    c_time = result["equal_effect_factor"] * result["alpha"]
    assert (1 - lam) * c_eng + lam * c_time == pytest.approx(result["objective"])


def test_station_plan_lists_every_joint_once(digraph):
    result, best_path = pycaalp.optimize_reduced(
        assembly_digraph=digraph, full_result_output=True
    )
    plan = pycaalp.station_plan(digraph, best_path)
    assert [row["step"] for row in plan] == list(range(1, 14))
    assert len({row["joint"] for row in plan}) == 13
    # The plan must follow the digraph layers, i.e. the assembly order
    by_layer = sorted(
        result["operations"], key=lambda edge: int(edge[0].split("_")[0])
    )
    assert [row["parts"] for row in plan] == [
        result["operations"][edge] for edge in by_layer
    ]
    for station, time in result["absolute_time_per_phase"].items():
        planned = sum(r["time"] for r in plan if r["station"] == station + 1)
        assert planned == pytest.approx(time)


def test_print_settings_shows_data_and_weights(digraph, capsys):
    pycaalp.print_settings(digraph, num_phases=3, w_balanced=0.8, solver="optimize")
    out = capsys.readouterr().out
    for text in ("Parts file", "ASP weights (mu)", "Stations", "3",
                 "PLP weight (lambda)", "0.8", "Collision check", "off"):
        assert text in out
    assert "none (full MIP on all edges)" in out


def test_print_settings_shows_the_edge_reduction(digraph, capsys):
    pycaalp.print_settings(digraph, num_phases=3, w_balanced=0.8,
                           solver="optimize_reduced", subgraph_percentage=1)
    out = capsys.readouterr().out
    edges = digraph.assembly_digraph.number_of_edges()
    for text in ("adaptive path-guided", "bl-union", "lambda grid 0, 0.5, 1",
                 "diverse", "lambda = 0.8", f"1 % of the edges (about {-(-edges // 100):,}",
                 "optimum of the subgraph"):
        assert text in out


def test_plot_plan_draws_every_station(digraph, tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    best_path = pycaalp.optimize_reduced(
        assembly_digraph=digraph, num_phases=3, subgraph_percentage=10
    )
    figure = pycaalp.plot_plan(digraph, best_path, file=tmp_path / "plan.png")
    legend = figure.legends[0]
    assert [t.get_text().split(":")[0] for t in legend.get_texts()] == [
        "Station 1", "Station 2", "Station 3"
    ]
    # Step labels are the texts in a circle; part names have no box
    steps = sorted(
        int(t.get_text()) for t in figure.axes[0].texts if t.get_bbox_patch()
    )
    assert steps == list(range(1, digraph.graph.number_of_edges() + 1))
    assert (tmp_path / "plan.png").stat().st_size > 0


def test_plot_sequence_has_one_panel_per_step(digraph, tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    best_path = pycaalp.optimize_reduced(
        assembly_digraph=digraph, num_phases=3, subgraph_percentage=10
    )
    figure = pycaalp.plot_sequence(digraph, best_path, file=tmp_path / "seq.png")
    titles = [ax.get_title() for ax in figure.axes if ax.get_title()]
    assert len(titles) == digraph.graph.number_of_edges()
    assert titles[0].startswith("1. ")
    assert (tmp_path / "seq.png").stat().st_size > 0
    pycaalp.plot_sequence(digraph, best_path, file=tmp_path / "seq.gif")
    from PIL import Image

    assert Image.open(tmp_path / "seq.gif").n_frames == digraph.graph.number_of_edges()
