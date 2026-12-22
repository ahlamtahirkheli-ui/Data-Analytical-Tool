from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def get_body():
    r = client.get("/target/markets")
    assert r.status_code == 200
    return r.json()


def test_target_endpoint_has_the_expected_parts():
    body = get_body()
    assert set(body) == {"countries", "groups", "summary", "cutoffs"}
    assert len(body["countries"]) == 36
    assert all(isinstance(v, (int, float)) for v in body["cutoffs"].values())


def test_known_lagging_countries_are_listed_with_their_segments():
    body = get_body()
    by_name = {c["country"]: c for c in body["countries"]}
    for name in ["Bosnia and Herzegovina", "Serbia", "T\u00fcrkiye", "Albania"]:
        assert by_name[name]["tier"] == "Lagging"
        assert by_name[name]["segment"] == "Lagging (no 2014 baseline)"
        assert by_name[name]["growth_2014_2020"] is None          # no 2014 value, so no growth
        assert by_name[name]["eu_member"] is False
    assert by_name["Bulgaria"]["tier"] == "Lagging" and by_name["Bulgaria"]["eu_member"] is True


def test_summary_lists_match_the_country_table():
    body = get_body()
    lagging = {c["country"] for c in body["countries"] if c["tier"] == "Lagging"}
    assert set(body["summary"]["lagging_countries"]) == lagging
    assert "Albania" in body["summary"]["lagging_non_eu"]
    assert "Bulgaria" in body["summary"]["lagging_eu_members"]


def test_groups_include_the_emerging_older_age_bands():
    body = get_body()
    emerging = set(body["summary"]["emerging_groups"])
    assert {"Age 55-64", "Age 45-54"} <= emerging
    assert all("All individuals" != g["group"] for g in body["groups"])      # benchmark is excluded