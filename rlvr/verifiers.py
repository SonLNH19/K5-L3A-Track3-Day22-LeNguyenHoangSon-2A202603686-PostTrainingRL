"""Integer and final-line verifiers."""

import re

LABEL = "Đáp số:"
# [0-9] chỉ khớp chữ số ASCII, khác \d khớp cả chữ số Unicode.
INTEGER = re.compile(r"0|-?[1-9][0-9]*")
FINAL_LINE = re.compile(r"Đáp số: (0|-?[1-9][0-9]*)")


def _canonical_int(value) -> bool:
    return isinstance(value, str) and INTEGER.fullmatch(value) is not None


def _is_index(value) -> bool:
    return type(value) is int and value >= 0


def _check_tokens(ids) -> None:
    if not isinstance(ids, list) or not all(_is_index(token) for token in ids):
        raise ValueError("completion_ids phải là list int không âm.")


def weak_verifier(text: str, answer: str) -> float:
    numbers = re.findall(r"-?[0-9]+", text)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0


def verify_integer(text: str, answer: str) -> float:
    """Chấm hợp đồng C0, xem slide 70.

    Bỏ whitespace Unicode ở hai đầu text. Chấp nhận đúng một chuỗi
    số nguyên ASCII chuẩn gồm 0 hoặc dấu trừ tùy chọn và chữ số đầu từ
    1 đến 9. Không chấp nhận dấu cộng, số 0 đầu, -0 hoặc whitespace
    bên trong. answer phải là str chuẩn nguyên, không có whitespace.
    So đúng chuỗi chuẩn với answer. Trả float 1.0 nếu đúng, 0.0 nếu
    còn lại, kể cả text/answer không phải str. Ví dụ 012 so với 12 cho 0.0.
    """
    # Pseudo-code
    # 1. text hoặc answer không phải str -> 0.0
    # 2. s = text.strip()
    # 3. s phải khớp mẫu số nguyên chuẩn: "0" hoặc "-"? + [1-9][0-9]* (chỉ chữ số ASCII)
    # 4. return 1.0 nếu s == answer (answer cũng phải chuẩn), ngược lại 0.0
    if not isinstance(text, str) or not _canonical_int(answer):
        return 0.0
    return float(text.strip() == answer and _canonical_int(text.strip()))


def parse_final_line(text: str) -> int | None:
    """Đọc định dạng C1 và trả int hoặc None, xem slide 70 và 73.

    Tách text bằng splitlines và bỏ qua dòng chỉ có whitespace khi tìm
    dòng cuối. Dòng cuối phải bắt đầu ở cột đầu bằng đúng nhãn Đáp số,
    dấu hai chấm, một dấu cách ASCII và đúng một số nguyên ASCII chuẩn
    theo C0. Không trim dòng này. Chỉ một dòng được bắt đầu bằng nhãn
    Đáp số: sau khi bỏ whitespace đầu dòng, kể cả dòng nhãn sai dạng.
    Text không phải str, thiếu dòng cuối hợp lệ hoặc giá trị không chuyển
    được thành int cho None. Ví dụ 'Tính 7 + 5.\nĐáp số: 12\n' trả 12.
    """
    # Pseudo-code
    # 1. Không phải str -> None.
    # 2. lines = text.splitlines(); bỏ các dòng chỉ có whitespace ở cuối.
    # 3. Đếm số dòng bắt đầu bằng "Đáp số:" (sau khi bỏ whitespace đầu dòng); khác 1 -> None.
    # 4. Dòng cuối phải đúng dạng "Đáp số: <số nguyên chuẩn C0>", không trim -> int(...)
    # 5. Ngược lại -> None.
    if not isinstance(text, str):
        return None
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines or sum(line.lstrip().startswith(LABEL) for line in lines) != 1:
        return None
    match = FINAL_LINE.fullmatch(lines[-1])
    return int(match.group(1)) if match else None


def verify_final_line(text: str, answer: str, truncated: bool = False) -> float:
    """Chấm hợp đồng C1, xem slide 70 và 73.

    Nhận text, answer str nguyên chuẩn C0 và truncated kiểu bool. Trả
    float 1.0 khi parse_final_line trả giá trị khớp answer và truncated
    là False. Hợp đồng sai, đối số sai kiểu, answer không chuẩn hoặc
    truncated=True nhận 0.0. Ví dụ 'Đáp số: 12' với answer '12' và
    truncated=True nhận 0.0.
    """
    # Pseudo-code
    # 1. Sai kiểu, answer không chuẩn C0 hoặc truncated=True -> 0.0
    # 2. value = parse_final_line(text)
    # 3. return 1.0 nếu value không phải None và str(value) == answer, ngược lại 0.0
    if (not isinstance(text, str) or not _canonical_int(answer) or type(truncated) is not bool
            or truncated):
        return 0.0
    value = parse_final_line(text)
    return float(value is not None and str(value) == answer)


def is_truncated(completion_ids: list[int], eos_token_id: int, max_len: int) -> bool:
    """Xét completion thô đã cắt padding sau EOS, xem slide 64.

    completion_ids là list token ID kiểu int không âm, eos_token_id là
    int không âm, max_len là int dương. Không nhận bool làm token ID,
    EOS hoặc giới hạn. Dữ liệu ngoài miền gây ValueError. Trả bool True
    nếu độ dài ≥ max_len và thiếu EOS ở mọi vị trí. List rỗng trả False.
    Ví dụ [0, 0] với EOS 1 và max_len=2 trả True, [0, 1] trả False.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu và miền (không nhận bool) -> ValueError.
    # 2. return len(completion_ids) >= max_len và eos_token_id không có trong completion_ids
    _check_tokens(completion_ids)
    if not _is_index(eos_token_id):
        raise ValueError("eos_token_id phải là int không âm.")
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    return len(completion_ids) >= max_len and eos_token_id not in completion_ids
