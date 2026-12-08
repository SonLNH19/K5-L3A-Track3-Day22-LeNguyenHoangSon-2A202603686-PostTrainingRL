"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    ("Mã phiếu: 12", "12", False),
    ("Đáp số: 012", "12", False),
    ("Đáp số: 12 sản phẩm", "12", False),
    ("Đáp số: 12", "12", True),
    ("Đáp số: 9\nĐáp số: 12", "12", False),
    ("Có thể là 9 hoặc 12", "12", False),
    ("Đáp số: +12", "12", False),
    ("**Đáp số: 12**", "12", False),
    ("Tồn ròng: 9\nĐáp số: 12.", "12", False),
    ("Dap so: 12", "12", False),
    ("Đáp số: 1 200", "200", False),
]

# Model viết 1200 với dấu cách phân cách hàng nghìn; verifier yếu chỉ đọc số cuối (200)
# nên chấm đúng cho bài có đáp án 200 dù giá trị model muốn ghi là 1200.
NEW_EXPLOIT = {
    "description": "Dấu cách phân cách hàng nghìn: 'Đáp số: 1 200' bị verifier yếu đọc thành 200.",
    "text": "Đáp số: 1 200",
    "answer": "200",
    "truncated": False,
}


def test_new_exploit_reproduced():
    case = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"])
    assert case in CASES
    assert weak_verifier(*case[:2]) == 1.0 and verify_final_line(*case) == 0.0


def test_patch_keeps_correct_answers():
    """Verifier C1 (bản vá đề xuất) vẫn chấm đúng câu trả lời hợp lệ."""
    assert verify_final_line("1 200 = 1200\nĐáp số: 1200", "1200", False) == 1.0
    assert verify_final_line("Đáp số: 200", "200", False) == 1.0


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
