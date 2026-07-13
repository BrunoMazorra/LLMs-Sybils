from analysis.oracle_landscape import FAMILIES, summarize_landscape


def test_oracle_landscape_crosses_exact_threshold():
    rows = summarize_landscape(range(5), (0.2, 1.0, 1.2), max_identities=5)
    assert len(rows) == len(FAMILIES) * 3
    for family in FAMILIES:
        by_rho = {row["rho"]: row for row in rows if row["family"] == family}
        assert by_rho[0.2]["oracle_sybil_rate"] == 1.0
        assert by_rho[1.0]["oracle_sybil_rate"] == 0.0
        assert by_rho[1.2]["oracle_sybil_rate"] == 0.0
