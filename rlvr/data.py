"""Split tasks and calibrate offline group sampling."""

import json
import math

from .prompting import prompt_hash

DIGITS = "0123456789"
SPLITS = ("train_pool", "dev", "heldout")
PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_int(value) -> bool:
    return type(value) is int


def _tokenize(expr: str) -> list[tuple[str, str]]:
    tokens, i = [], 0
    while i < len(expr):
        ch = expr[i]
        if ch.isspace():
            i += 1
        elif ch in DIGITS:
            j = i
            while j < len(expr) and expr[j] in DIGITS:
                j += 1
            tokens.append(("num", expr[i:j]))
            i = j
        elif ch in "+-*()":
            tokens.append(("op", ch))
            i += 1
        else:
            raise ValueError(f"Ký tự ngoài miền: {ch!r}")
    return tokens


def _parse(expr: str):
    """Parse thành cây (op, trái, phải) hoặc int; dấu âm một ngôi phải đứng liền trước literal."""
    tokens = _tokenize(expr)
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def take():
        nonlocal pos
        token = peek()
        if token is None:
            raise ValueError("Biểu thức kết thúc sớm.")
        pos += 1
        return token

    def factor():
        kind, value = take()
        if kind == "num":
            return int(value)
        if value == "-":
            nxt = peek()
            if nxt is None or nxt[0] != "num" or not adjacent[pos - 1]:
                raise ValueError("Dấu âm chỉ được đứng liền trước literal.")
            take()
            return -int(nxt[1])
        if value == "(":
            node = additive()
            if take() != ("op", ")"):
                raise ValueError("Thiếu ngoặc đóng.")
            return node
        raise ValueError(f"Token không hợp lệ: {value}")

    def term():
        node = factor()
        while peek() == ("op", "*"):
            take()
            node = ("*", node, factor())
        return node

    def additive():
        node = term()
        while peek() in (("op", "+"), ("op", "-")):
            op = take()[1]
            node = (op, node, term())
        return node

    # adjacent[i]: token i là dấu - và token kế tiếp bắt đầu ngay sau nó (không khoảng trắng).
    adjacent, cursor = [], 0
    for kind, value in tokens:
        start = expr.index(value, cursor)
        cursor = start + len(value)
        adjacent.append(cursor < len(expr) and expr[cursor] in DIGITS)
    if not tokens:
        raise ValueError("Biểu thức rỗng.")
    tree = additive()
    if pos != len(tokens):
        raise ValueError("Thừa token sau biểu thức.")
    return tree


def _canonical(node) -> str:
    if isinstance(node, int):
        return str(node)
    op, left, right = node
    left, right = _canonical(left), _canonical(right)
    if op in "+*":
        left, right = sorted((left, right))
    return f"({left}{op}{right})"


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    return _canonical(_parse(expr))


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if not isinstance(rows, list) or not isinstance(heldout_families, (tuple, list)) or not all(
            isinstance(family, str) and family for family in heldout_families):
        raise ValueError("rows phải là list và heldout_families là dãy tên họ.")
    held = set(heldout_families)
    planned = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        for key in ("id", "family", "expr"):
            if not isinstance(row.get(key), str) or (key != "expr" and not row[key]):
                raise ValueError(f"Trường {key} không hợp lệ.")
        prompt = row.get("prompt")
        if not isinstance(prompt, list) or not prompt or not all(isinstance(m, dict) for m in prompt):
            raise ValueError(f"Prompt không hợp lệ: {row['id']}")
        if row.get("split") not in SPLITS:
            raise ValueError(f"Split không hợp lệ: {row['id']}")
        if row["family"] in held:
            target = "heldout"
        elif row["split"] in ("train_pool", "dev"):
            target = row["split"]
        else:
            raise ValueError(f"Họ train/dev không được nằm ở heldout: {row['id']}")
        fingerprint = expr_fingerprint(row["expr"])
        canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
        planned.append(((row["id"], PRIORITY[target], canonical), target, row, fingerprint))
    planned.sort(key=lambda item: item[0])
    result = {name: [] for name in SPLITS}
    seen_ids, seen_prompts, seen_prints = set(), set(), set()
    for _, target, row, fingerprint in planned:
        digest = prompt_hash(row["prompt"])
        if row["id"] in seen_ids or digest in seen_prompts or fingerprint in seen_prints:
            continue
        seen_ids.add(row["id"])
        seen_prompts.add(digest)
        seen_prints.add(fingerprint)
        result[target].append(row)
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int ít nhất 1.")
    if p in (0, 1) or G == 1:
        return 1.0
    return float(p ** G + (1 - p) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    by_id = _passrate_table(passrates)
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("Cần 0 <= lo <= hi <= 8.")
    if type(per_family) is not bool:
        raise ValueError("per_family phải là bool.")
    eligible = sorted((row for row in by_id.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError("Không đủ bài đủ điều kiện.")
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    queues = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    order = sorted(queues)
    cursors = dict.fromkeys(order, 0)
    selected = []
    while len(selected) < n:
        for family in order:
            if len(selected) == n:
                break
            if cursors[family] < len(queues[family]):
                selected.append(queues[family][cursors[family]])
                cursors[family] += 1
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    by_id = _passrate_table(passrates)
    if not isinstance(ids, list) or not all(isinstance(task_id, str) for task_id in ids):
        raise ValueError("ids phải là list str.")
    if len(set(ids)) != len(ids):
        raise ValueError("ID yêu cầu bị lặp.")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int ít nhất 1.")
    missing = [task_id for task_id in ids if task_id not in by_id]
    if missing:
        raise ValueError(f"Thiếu ID: {missing[0]}")
    if not ids:
        return 0.0
    return math.fsum(zero_std_prob(by_id[task_id]["c"] / 8, G) for task_id in ids) / len(ids)


def _passrate_table(passrates: list[dict]) -> dict[str, dict]:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    table = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        task_id, family, c = row.get("id"), row.get("family"), row.get("c")
        if not isinstance(task_id, str) or not task_id or not isinstance(family, str) or not family:
            raise ValueError("id và family phải là str khác rỗng.")
        if not _is_int(c) or not 0 <= c <= 8:
            raise ValueError(f"c ngoài miền: {task_id}")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError(f"n phải bằng 8: {task_id}")
        if task_id in table:
            raise ValueError(f"ID trùng: {task_id}")
        table[task_id] = row
    return table
