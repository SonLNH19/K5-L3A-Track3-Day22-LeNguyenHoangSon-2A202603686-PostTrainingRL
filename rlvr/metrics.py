"""Pass-at-k and paired, family-stratified intervals."""

from fractions import Fraction
import math
import random


def _is_real(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _check_row(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    for key in ("checkpoint", "family", "id"):
        if not isinstance(row.get(key), str) or not row[key]:
            raise ValueError(f"Trường {key} phải là str khác rỗng.")
    for key in ("greedy", "formatted", "truncated"):
        if type(row.get(key)) is not bool:
            raise ValueError(f"Trường {key} phải là bool.")
    for key in ("sample_idx", "length"):
        if type(row.get(key)) is not int or row[key] < 0:
            raise ValueError(f"Trường {key} phải là int không âm.")
    if type(row.get("correct")) is not int or row["correct"] not in (0, 1):
        raise ValueError("correct phải là int 0 hoặc 1.")


def _summary(pairs: list[dict], k_list) -> dict:
    """Gộp các cặp (checkpoint, id): pass@k trên mẫu thường, các tỷ lệ trên mọi dòng."""
    summary = {}
    for k in k_list:
        summary[f"pass_at_{k}"] = math.fsum(
            pass_at_k(len(pair["regular"]), sum(row["correct"] for row in pair["regular"]), k)
            for pair in pairs) / len(pairs)
    greedy = [pair["greedy"][0] for pair in pairs]
    every = [row for pair in pairs for row in pair["regular"] + pair["greedy"]]
    summary["greedy_accuracy"] = sum(row["correct"] for row in greedy) / len(greedy)
    summary["format_rate"] = sum(row["formatted"] for row in every) / len(every)
    summary["truncation_rate"] = sum(row["truncated"] for row in every) / len(every)
    summary["mean_length"] = sum(row["length"] for row in every) / len(every)
    return summary


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if not all(type(value) is int for value in (n, c, k)) or not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần int 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if not all(isinstance(data, dict) for data in (a, b, families)):
        raise ValueError("a, b, families phải là dict.")
    ids = set(a)
    if not ids or set(b) != ids or set(families) != ids:
        raise ValueError("Ba dict phải có cùng tập ID khác rỗng.")
    if not all(isinstance(task_id, str) and task_id for task_id in ids):
        raise ValueError("ID phải là str khác rỗng.")
    if not all(_is_real(data[task_id]) for data in (a, b) for task_id in ids):
        raise ValueError("a và b phải chứa số hữu hạn.")
    if not all(isinstance(families[task_id], str) and families[task_id] for task_id in ids):
        raise ValueError("Tên họ phải là str khác rỗng.")
    if type(iters) is not int or iters < 1 or type(seed) is not int:
        raise ValueError("iters phải là int dương, seed là int.")
    delta = {task_id: a[task_id] - b[task_id] for task_id in ids}
    strata = {}
    for task_id in sorted(ids):
        strata.setdefault(families[task_id], []).append(delta[task_id])
    groups = [strata[family] for family in sorted(strata)]
    total = len(ids)
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        draws = [values[rng.randrange(len(values))] for values in groups for _ in values]
        means.append(math.fsum(draws) / total)
    means.sort()
    lo = means[math.ceil(Fraction(1, 40) * iters) - 1]
    hi = means[math.ceil(Fraction(39, 40) * iters) - 1]
    return math.fsum(delta.values()) / total, lo, hi


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not isinstance(k_list, (list, tuple)) or len(set(k_list)) != len(k_list) or not all(
            type(k) is int and k >= 1 for k in k_list):
        raise ValueError("k_list phải là dãy int dương duy nhất.")
    if not rows:
        return {}
    pairs = {}
    for row in rows:
        _check_row(row)
        pair = pairs.setdefault((row["checkpoint"], row["id"]),
                                {"family": row["family"], "indices": set(), "regular": [], "greedy": []})
        if pair["family"] != row["family"]:
            raise ValueError(f"ID thuộc nhiều họ: {row['id']}")
        if row["sample_idx"] in pair["indices"]:
            raise ValueError(f"Trùng sample_idx: {row['id']}")
        pair["indices"].add(row["sample_idx"])
        pair["greedy" if row["greedy"] else "regular"].append(row)
    for (checkpoint, task_id), pair in pairs.items():
        if not pair["regular"] or len(pair["greedy"]) != 1:
            raise ValueError(f"Cần ít nhất một mẫu thường và đúng một greedy: {checkpoint} {task_id}")
        if any(k > len(pair["regular"]) for k in k_list):
            raise ValueError(f"k lớn hơn số mẫu thường: {checkpoint} {task_id}")
    result = {}
    for checkpoint in sorted({key[0] for key in pairs}):
        mine = [pair for key, pair in pairs.items() if key[0] == checkpoint]
        summary = _summary(mine, k_list)
        summary["by_family"] = {family: _summary([pair for pair in mine if pair["family"] == family], k_list)
                                for family in sorted({pair["family"] for pair in mine})}
        result[checkpoint] = summary
    return result
