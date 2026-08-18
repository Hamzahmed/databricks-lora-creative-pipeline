import pytest

from creative_lora.models import CandidateScore
from creative_lora.quality import parse_score_response, rank_candidates


def test_score_parser_and_total() -> None:
    raw = '''```json\n{"resembles_target":5,"visual_quality":4,"style_fit":3,"notes":"good"}\n```'''
    score = parse_score_response(raw, image_path="a.png")
    assert score.overall == 12
    assert score.notes == "good"


def test_score_bounds_and_ranking() -> None:
    with pytest.raises(ValueError):
        parse_score_response(
            '{"resembles_target":0,"visual_quality":4,"style_fit":4}',
            image_path="x",
        )
    with pytest.raises(ValueError):
        CandidateScore("x.png", 6, 4, 4)
    rows = [
        CandidateScore("b.png", 5, 5, 5),
        CandidateScore("a.png", 4, 4, 4),
        CandidateScore("c.png", 3, 3, 3),
    ]
    assert [row.image_path for row in rank_candidates(rows, threshold=12)] == ["b.png", "a.png"]
