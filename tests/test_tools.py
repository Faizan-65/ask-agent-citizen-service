"""Deterministic tool tests: fee calculator + processing-date calculator."""
from datetime import date

from src.config import Settings
from src.tools import (
    FeeCalculator,
    ProcessingDateCalculator,
    extract_passport_attributes,
    extract_processing_type,
    parse_date,
)


def test_fee_passport_verified(settings):
    calc = FeeCalculator(settings)
    result = calc.calculate("passport",
                            {"pages": 36, "validity_years": 5}, "urgent")
    assert result.status == "ok"
    assert result.result["fee_pkr"] == 15000
    assert "dgip.gov.pk" in result.result["source_url"]
    assert result.result["verification_status"] == "verified_official_site"


def test_fee_licence_with_breakdown(settings):
    calc = FeeCalculator(settings)
    result = calc.calculate("driving_licence",
                            {"service_type": "regular",
                             "vehicle_category": "car_jeep"}, "normal")
    assert result.status == "ok"
    assert result.result["fee_pkr"] == 1830
    assert result.result["breakdown"]["licence_fee_pkr"] == 1350


def test_fee_unavailable_when_no_options(settings):
    calc = FeeCalculator(settings)
    result = calc.calculate("nadra", {"service_type": "crc"}, "normal")
    assert result.status == "unavailable"
    assert "cannot" in result.human_readable.lower() or \
           "not available" in result.human_readable.lower()


def test_fee_unavailable_for_unknown_category(settings):
    calc = FeeCalculator(settings)
    result = calc.calculate("space_licence", None, "normal")
    assert result.status == "unavailable"


def test_fee_processing_type_not_listed(settings):
    calc = FeeCalculator(settings)
    result = calc.calculate("passport", {"pages": 36, "validity_years": 5},
                            "executive")
    assert result.status == "unavailable"
    assert "Available options" in result.human_readable


def test_processing_date_official_normal(settings):
    calc = ProcessingDateCalculator(settings)
    result = calc.estimate("passport", date(2026, 12, 1), "normal")
    assert result.status == "ok"
    assert result.result["basis"] == "officially_published"
    assert result.result["expected_date"] == "2026-12-30"
    assert result.result["duration_days"] == 21
    assert result.result["is_official"] is True


def test_processing_date_official_urgent(settings):
    calc = ProcessingDateCalculator(settings)
    result = calc.estimate("passport", date(2026, 11, 30), "urgent")
    assert result.status == "ok"
    assert result.result["expected_date"] == "2026-12-07"
    assert result.result["weekend_days_skipped"] >= 2


def test_processing_date_user_estimate(settings):
    calc = ProcessingDateCalculator(settings)
    result = calc.estimate("cnic", date(2026, 12, 1),
                           user_days=10, counting="working_days")
    assert result.status == "ok"
    assert result.result["basis"] == "user_provided_estimate"
    assert result.result["is_official"] is False


def test_processing_date_unavailable_without_rule(settings):
    calc = ProcessingDateCalculator(settings)
    result = calc.estimate("cnic", date(2026, 12, 1))
    assert result.status == "unavailable"
    assert "not published" in result.human_readable.lower() or \
           "cannot estimate" in result.human_readable.lower()


def test_working_days_skip_weekends(settings):
    calc = ProcessingDateCalculator(settings)
    # Monday 2026-11-30 + 5 working days -> Monday 2026-12-07 (4 days skipped)
    end, skipped = calc.add_working_days(date(2026, 11, 30), 5)
    assert end == date(2026, 12, 7)
    assert skipped == 2


def test_calendar_days_count_all(settings):
    calc = ProcessingDateCalculator(settings)
    end, skipped = calc.add_calendar_days(date(2026, 11, 30), 5)
    assert end == date(2026, 12, 5)
    assert skipped == 1  # only Saturday (5 Dec) falls inside the range


def test_parse_date_formats():
    assert parse_date("submitted on 2026-12-01 at 9am") == date(2026, 12, 1)
    assert parse_date("apply by 01/12/2026") == date(2026, 12, 1)
    assert parse_date("on 15 March 2026") == date(2026, 3, 15)
    assert parse_date("March 15, 2026") == date(2026, 3, 15)
    assert parse_date("no date here") is None
    today = parse_date("today")
    assert today is not None


def test_attribute_extraction():
    attrs = extract_passport_attributes("fee for a 36-page 5-year passport")
    assert attrs == {"pages": 36, "validity_years": 5}
    assert extract_processing_type("how much for urgent processing?") == "urgent"
    assert extract_processing_type("normal category fee") == "normal"
    assert extract_processing_type("what about a passport?") is None
