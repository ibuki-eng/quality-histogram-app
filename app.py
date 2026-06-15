import math
import re
import unicodedata
from decimal import Decimal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib import font_manager

try:
    # Streamlit Community Cloudなど、日本語フォントが少ない環境で文字化けを防ぎます。
    import japanize_matplotlib  # noqa: F401
except ImportError:
    japanize_matplotlib = None


st.set_page_config(
    page_title="QCヒストグラム作成アプリ",
    page_icon="📊",
    layout="wide",
)


def setup_japanese_font() -> None:
    """利用できる日本語フォントを選び、グラフの文字化けを減らします。"""
    font_candidates = [
        "Yu Gothic",
        "Meiryo",
        "MS Gothic",
        "Noto Sans CJK JP",
        "Noto Sans JP",
        "IPAexGothic",
        "IPAGothic",
    ]
    installed_fonts = {font.name for font in font_manager.fontManager.ttflist}
    for font_name in font_candidates:
        if font_name in installed_fonts:
            plt.rcParams["font.family"] = font_name
            break
    plt.rcParams["axes.unicode_minus"] = False


setup_japanese_font()


def normalize_text(text: str) -> str:
    """全角数字や全角カンマを半角にそろえて、入力ミスを減らします。"""
    return unicodedata.normalize("NFKC", text).replace("、", ",")


def parse_data(text: str) -> tuple[list[float], list[str]]:
    """改行、タブ、カンマ、スペースで区切られた数値データを読み取ります。"""
    normalized = normalize_text(text.strip())
    if not normalized:
        return [], []

    # Excelからの貼り付けを想定し、空白類とカンマを区切り文字として扱います。
    tokens = [token for token in re.split(r"[\s,]+", normalized) if token]

    values: list[float] = []
    invalid_tokens: list[str] = []
    for token in tokens:
        try:
            value = float(token)
            if not math.isfinite(value):
                invalid_tokens.append(token)
            else:
                values.append(value)
        except ValueError:
            invalid_tokens.append(token)

    return values, invalid_tokens


def parse_optional_number(text: str, label: str) -> tuple[float | None, str | None]:
    """USL、LSLの任意入力欄を数値に変換します。空欄ならNoneを返します。"""
    normalized = normalize_text(text.strip())
    if not normalized:
        return None, None

    try:
        value = float(normalized)
    except ValueError:
        return None, f"{label}は数値で入力してください。入力値: {text}"

    if not math.isfinite(value):
        return None, f"{label}は有限の数値で入力してください。入力値: {text}"

    return value, None


def decimal_places(value: float) -> int:
    """測定単位に合わせて、表示する小数桁数を決めます。"""
    decimal_value = Decimal(str(value)).normalize()
    return max(0, -decimal_value.as_tuple().exponent)


def format_number(value: float, places: int) -> str:
    """度数表や統計量で、余分な0を出しすぎないように表示します。"""
    text = f"{value:.{max(places, 6)}f}"
    text = text.rstrip("0").rstrip(".")
    return text if text else "0"


def calculate_class_width(data: list[float], unit: float) -> tuple[float, float]:
    """QCで使う階級幅 c = (最大値 - 最小値) / sqrt(n) を測定単位に丸めます。"""
    data_range = max(data) - min(data)
    raw_width = data_range / math.sqrt(len(data))
    rounded_width = round(raw_width / unit) * unit

    # データ範囲が0、または丸めで0になった場合でもヒストグラムを作れるようにします。
    if rounded_width <= 0:
        rounded_width = unit

    return raw_width, rounded_width


def build_class_edges(data: list[float], unit: float, class_width: float) -> list[float]:
    """最小値 - 測定単位/2 から始め、最大値を含むまで階級境界を作ります。"""
    min_value = min(data)
    max_value = max(data)

    # Decimalを使うことで、0.1や0.01の足し算による表示上の誤差を抑えます。
    lower_edge = Decimal(str(min_value)) - (Decimal(str(unit)) / Decimal("2"))
    width = Decimal(str(class_width))
    max_decimal = Decimal(str(max_value))

    edges = [lower_edge]
    while edges[-1] < max_decimal:
        edges.append(edges[-1] + width)

        # 念のため、異常な入力で無限ループにならないようにします。
        if len(edges) > 10000:
            raise ValueError("階級数が多すぎます。測定単位や入力データを確認してください。")

    # matplotlibとnumpyで扱えるようにfloatへ戻します。
    return [float(edge) for edge in edges]


def make_frequency_table(data: list[float], edges: list[float], places: int) -> pd.DataFrame:
    """階級境界に従って度数表を作ります。最後の階級だけ上側境界を含みます。"""
    counts, _ = np.histogram(data, bins=edges)

    rows = []
    for index, count in enumerate(counts):
        lower = edges[index]
        upper = edges[index + 1]
        upper_rule = "以下" if index == len(counts) - 1 else "未満"
        rows.append(
            {
                "階級": f"{index + 1}",
                "区間": f"{format_number(lower, places)} 以上 {format_number(upper, places)} {upper_rule}",
                "下側境界": format_number(lower, places),
                "上側境界": format_number(upper, places),
                "度数": int(count),
            }
        )

    return pd.DataFrame(rows)


def count_out_of_spec(data: list[float], usl: float | None, lsl: float | None) -> int | None:
    """規格外データ数を数えます。USLは超過、LSLは未満を規格外とします。"""
    if usl is None and lsl is None:
        return None

    count = 0
    if usl is not None:
        count += sum(value > usl for value in data)
    if lsl is not None:
        count += sum(value < lsl for value in data)
    return count


def show_histogram(
    data: list[float],
    edges: list[float],
    unit_label: str,
    usl: float | None,
    lsl: float | None,
) -> None:
    """matplotlibでヒストグラムを作成し、Streamlit画面に表示します。"""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(data, bins=edges, edgecolor="black", color="#4C78A8", alpha=0.85)

    if usl is not None:
        ax.axvline(usl, color="#D62728", linestyle="--", linewidth=2, label="USL")
    if lsl is not None:
        ax.axvline(lsl, color="#2CA02C", linestyle="--", linewidth=2, label="LSL")

    ax.set_title("品質管理ヒストグラム")
    ax.set_xlabel(f"測定値（測定単位: {unit_label}）")
    ax.set_ylabel("度数")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    if usl is not None or lsl is not None:
        ax.legend()

    st.pyplot(fig)
    plt.close(fig)


def main() -> None:
    st.title("品質管理向けヒストグラム作成Webアプリ")
    st.write("数値データを貼り付けて、QCで使いやすい階級幅のヒストグラム、度数表、統計量を表示します。")

    with st.form("histogram_form"):
        data_text = st.text_area(
            "データ入力欄",
            height=220,
            placeholder="例: 12.3, 12.4, 12.5\nまたはExcelから縦一列のデータを貼り付け",
            help="改行、タブ、カンマ、スペース区切りに対応しています。",
        )

        col1, col2, col3 = st.columns(3)
        with col1:
            unit = st.number_input(
                "測定単位",
                min_value=0.000000001,
                value=0.01,
                step=0.01,
                format="%.10f",
                help="例: 0.1、0.01、0.001",
            )
        with col2:
            usl_text = st.text_input("上側規格値 USL（任意）", placeholder="空欄でも可")
        with col3:
            lsl_text = st.text_input("下側規格値 LSL（任意）", placeholder="空欄でも可")

        submitted = st.form_submit_button("実行", type="primary")

    if not submitted:
        st.info("データを入力して「実行」ボタンを押してください。")
        return

    values, invalid_tokens = parse_data(data_text)
    usl, usl_error = parse_optional_number(usl_text, "USL")
    lsl, lsl_error = parse_optional_number(lsl_text, "LSL")

    # 入力エラーはまとめて表示し、計算を止めます。
    errors = []
    if not data_text.strip():
        errors.append("データを入力してください。")
    if invalid_tokens:
        errors.append(f"数値に変換できない値があります: {', '.join(invalid_tokens)}")
    if unit <= 0:
        errors.append("測定単位は0より大きい値を入力してください。")
    if usl_error:
        errors.append(usl_error)
    if lsl_error:
        errors.append(lsl_error)
    if usl is not None and lsl is not None and usl <= lsl:
        errors.append("USLはLSLより大きい値を入力してください。")
    if data_text.strip() and len(values) < 2:
        errors.append("データ数が2未満です。標本標準偏差を計算できません。")

    if errors:
        for error in errors:
            st.error(error)
        return

    try:
        data_array = np.array(values, dtype=float)
        n = len(values)
        min_value = float(np.min(data_array))
        max_value = float(np.max(data_array))
        mean_value = float(np.mean(data_array))
        sample_std = float(np.std(data_array, ddof=1))
        _, class_width = calculate_class_width(values, unit)
        class_count_hint = round(math.sqrt(n))
        edges = build_class_edges(values, unit, class_width)
        actual_class_count = len(edges) - 1
    except ValueError as error:
        st.error(str(error))
        return

    places = max(decimal_places(unit), decimal_places(class_width))
    frequency_table = make_frequency_table(values, edges, places)
    out_of_spec_count = count_out_of_spec(values, usl, lsl)

    st.subheader("ヒストグラム")
    show_histogram(values, edges, format_number(unit, places), usl, lsl)

    stat_rows = [
        {"項目": "データ数 n", "値": n},
        {"項目": "最小値", "値": format_number(min_value, places)},
        {"項目": "最大値", "値": format_number(max_value, places)},
        {"項目": "平均値", "値": format_number(mean_value, places)},
        {"項目": "標本標準偏差 s", "値": format_number(sample_std, places)},
        {"項目": "階級幅 c", "値": format_number(class_width, places)},
        {"項目": "階級数の目安 k", "値": class_count_hint},
        {"項目": "実際の階級数", "値": actual_class_count},
    ]

    if usl is not None:
        stat_rows.append({"項目": "上側規格値 USL", "値": format_number(usl, places)})
    if lsl is not None:
        stat_rows.append({"項目": "下側規格値 LSL", "値": format_number(lsl, places)})
    if out_of_spec_count is not None:
        stat_rows.append({"項目": "規格外データ数", "値": out_of_spec_count})

    if usl is not None and lsl is not None:
        if sample_std == 0:
            stat_rows.append({"項目": "Cp", "値": "計算不能（s = 0）"})
            stat_rows.append({"項目": "Cpk", "値": "計算不能（s = 0）"})
        else:
            cp = (usl - lsl) / (6 * sample_std)
            cpk = min((usl - mean_value) / (3 * sample_std), (mean_value - lsl) / (3 * sample_std))
            stat_rows.append({"項目": "Cp", "値": format_number(cp, 4)})
            stat_rows.append({"項目": "Cpk", "値": format_number(cpk, 4)})

    col_left, col_right = st.columns([1, 1.2])
    with col_left:
        st.subheader("統計量")
        st.dataframe(pd.DataFrame(stat_rows).astype(str), width="stretch", hide_index=True)
    with col_right:
        st.subheader("度数表")
        st.dataframe(frequency_table, width="stretch", hide_index=True)

    st.caption("注: 度数表は原則として「下側境界以上、上側境界未満」、最後の階級のみ「下側境界以上、上側境界以下」です。")


if __name__ == "__main__":
    main()
