from utils.generate_monitoring_scenarios import generate_scenarios


def test_monitoring_scenarios_are_reproducible(tmp_path):
    output_dir = generate_scenarios(tmp_path, sample_size=20)
    assert (output_dir / "stable.csv").exists()
    assert (output_dir / "drifted.csv").exists()
    assert (output_dir / "labeled_bad_performance.csv").exists()

