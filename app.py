import os
import io
import uuid
import base64
import warnings
import traceback

import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template, send_file
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from docx import Document
from docx.shared import Inches, Pt

warnings.filterwarnings("ignore")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def _read_csv(file_storage):
    raw = file_storage.read()
    for enc in ("utf-8", "utf-8-sig", "gbk", "gb2312", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc)
        except Exception:
            continue
    raise ValueError("无法解析 CSV 文件编码，请确保使用 UTF-8 或 GBK 编码。")


def _preprocess(df, target_col, id_col=None):
    if id_col and id_col in df.columns:
        df = df.drop(columns=[id_col])

    y_series = df[target_col].copy()
    X_df = df.drop(columns=[target_col]).copy()

    num_cols = X_df.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in X_df.columns if c not in num_cols]
    
    for c in num_cols:
        X_df[c] = X_df[c].fillna(X_df[c].median())
    for c in cat_cols:
        X_df[c] = X_df[c].fillna(
            X_df[c].mode().iloc[0] if not X_df[c].mode().empty else "Unknown"
        )

    label_encoders = {}
    for c in cat_cols:
        le = LabelEncoder()
        X_df[c] = le.fit_transform(X_df[c].astype(str))
        label_encoders[c] = le

    target_le = None
    is_target_numeric = pd.api.types.is_numeric_dtype(y_series)
    if not is_target_numeric:
        y_series = y_series.fillna(
            y_series.mode().iloc[0] if not y_series.mode().empty else "Unknown"
        )
        target_le = LabelEncoder()
        y_series = pd.Series(
            target_le.fit_transform(y_series.astype(str)), name=target_col
        )
    else:
        y_series = y_series.fillna(y_series.median())

    feature_names = X_df.columns.tolist()
    return (
        X_df.values,
        y_series.values,
        feature_names,
        label_encoders,
        cat_cols,
        target_le,
    )

def _metrics(y_true, y_pred):
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(
            precision_score(y_true, y_pred, average="weighted", zero_division=0), 4
        ),
        "recall": round(
            recall_score(y_true, y_pred, average="weighted", zero_division=0), 4
        ),
        "f1": round(f1_score(y_true, y_pred, average="weighted", zero_division=0), 4),
    }

def run_decision_tree(X_train, X_test, y_train, y_test, feature_names, target_le):
    clf = DecisionTreeClassifier(max_depth=5, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    m = _metrics(y_test, y_pred)

    importances = clf.feature_importances_
    ranked = sorted(zip(feature_names, importances), key=lambda x: -x[1])
    feat_importance = [{"feature": f, "importance": round(v, 4)} for f, v in ranked]

    tree = clf.tree_
    splits = []
    for i in range(min(10, tree.node_count)):
        if tree.feature[i] >= 0:
            splits.append(
                {
                    "feature": feature_names[tree.feature[i]],
                    "threshold": round(float(tree.threshold[i]), 4),
                    "gini": round(float(tree.impurity[i]), 4),
                }
            )

    return {
        "algorithm": "Decision Tree",
        "params": "max_depth=5, random_state=42, criterion=gini",
        "metrics": m,
        "feature_importance": feat_importance,
        "splits": splits[:6],
    }


def run_logistic_regression(X_train, X_test, y_train, y_test, feature_names, target_le):
    clf = LogisticRegression(max_iter=200, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    m = _metrics(y_test, y_pred)

    coefs = clf.coef_
    if coefs.shape[0] == 1:
        betas = coefs[0]
    else:
        betas = np.mean(coefs, axis=0)

    coef_table = []
    for f, b in zip(feature_names, betas):
        odds = round(float(np.exp(b)), 4)
        coef_table.append(
            {
                "feature": f,
                "beta": round(float(b), 4),
                "OR": odds,
                "direction": str(b)
            }
        )
    coef_table.sort(key=lambda x: -abs(x["beta"]))

    intercept = (
        float(clf.intercept_[0])
        if clf.intercept_.shape[0] == 1
        else [round(float(v), 4) for v in clf.intercept_]
    )

    return {
        "algorithm": "Logistic Regression",
        "params": "max_iter=200, random_state=42",
        "formula": "log(p/(1-p)) = β₀ + β₁x₁ + β₂x₂ + ...",
        "metrics": m,
        "intercept": round(intercept, 4) if isinstance(intercept, float) else intercept,
        "coefficients": coef_table,
    }


def run_knn(X_train, X_test, y_train, y_test, feature_names, target_le):
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = KNeighborsClassifier(n_neighbors=5)
    clf.fit(X_train_s, y_train)
    y_pred = clf.predict(X_test_s)
    m = _metrics(y_test, y_pred)

    return {
        "algorithm": "KNN",
        "params": "n_neighbors=5, metric=euclidean, StandardScaler=True",
        "metrics": m,
        "k": 5,
        "distance_metric": "euclidean",
        "note": "数据已使用 StandardScaler 标准化后再训练",
    }


def run_naive_bayes(X_train, X_test, y_train, y_test, feature_names, target_le):
    clf = GaussianNB()
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    m = _metrics(y_test, y_pred)

    priors = clf.class_prior_
    class_labels = clf.classes_
    if target_le is not None:
        class_labels = target_le.inverse_transform(class_labels)
    prior_list = [
        {"class": str(c), "prior": round(float(p), 4)}
        for c, p in zip(class_labels, priors)
    ]

    return {
        "algorithm": "Naive Bayes",
        "params": "GaussianNB (default)",
        "metrics": m,
        "priors": prior_list,
    }

def run_association_rules(df, target_col, id_col=None):
    work = df.copy()
    if id_col and id_col in work.columns:
        work = work.drop(columns=[id_col])

    for c in work.select_dtypes(include=["number"]).columns:
        try:
            work[c] = pd.qcut(work[c], q=3, duplicates="drop").astype(str)
        except Exception:
            try:
                work[c] = pd.cut(work[c], bins=3, duplicates="drop").astype(str)
            except Exception:
                work[c] = work[c].astype(str)
    
    for c in work.columns:
        work[c] = work[c].astype(str).fillna("Missing")

    transactions = []
    for _, row in work.iterrows():
        t = [f"{c}={row[c]}" for c in work.columns]
        transactions.append(t)

    te = TransactionEncoder()
    te_arr = te.fit(transactions).transform(transactions)
    te_df = pd.DataFrame(te_arr, columns=te.columns_)

    freq = apriori(te_df, min_support=0.1, use_colnames=True)
    if freq.empty:
        return {
            "algorithm": "Association Rules",
            "params": "min_support=0.1, min_confidence=0.6",
            "metrics": None,
            "rules": [],
            "note": "未找到满足条件的频繁项集",
        }

    rules = association_rules(freq, metric="confidence", min_threshold=0.6)
    if rules.empty:
        return {
            "algorithm": "Association Rules",
            "params": "min_support=0.1, min_confidence=0.6",
            "metrics": None,
            "rules": [],
            "note": "未找到满足条件的关联规则",
        }

    rules_sorted = rules.sort_values("lift", ascending=False).head(30)
    rule_list = []
    for _, r in rules_sorted.iterrows():
        rule_list.append(
            {
                "antecedent": ", ".join(list(r["antecedents"])),
                "consequent": ", ".join(list(r["consequents"])),
                "support": round(float(r["support"]), 4),
                "confidence": round(float(r["confidence"]), 4),
                "lift": round(float(r["lift"]), 4),
            }
        )

    return {
        "algorithm": "Association Rules",
        "params": "min_support=0.1, min_confidence=0.6",
        "metrics": None,
        "rules": rule_list,
    }

def correlation_analysis(df, target_col, id_col=None):
    work = df.copy()
    if id_col and id_col in work.columns:
        work = work.drop(columns=[id_col])

    num_cols = work.select_dtypes(include=["number"]).columns.tolist()
    if target_col in num_cols:
        num_cols.remove(target_col)
    
    target = work[target_col]
    if not pd.api.types.is_numeric_dtype(target):
        le = LabelEncoder()
        target = pd.Series(
            le.fit_transform(target.astype(str).fillna("Unknown")), name=target_col
        )
    else:
        target = target.fillna(target.median())

    results = []
    for c in num_cols:
        col = work[c].fillna(work[c].median())
        if col.std() == 0 or target.std() == 0:
            continue
        r, p = stats.pearsonr(col, target)
        if p < 0.001:
            sig = "***（极其显著）"
        elif p < 0.01:
            sig = "**（高度显著）"
        elif p < 0.05:
            sig = "*（显著）"
        else:
            sig = "不显著"
        results.append(
            {
                "feature": c,
                "r": round(float(r), 4),
                "p_value": round(float(p), 6),
                "significance": sig,
            }
        )
    results.sort(key=lambda x: -abs(x["r"]))
    return results

def make_comparison_chart(algo_results):
    items = [r for r in algo_results if r.get("metrics")]
    if not items:
        return None

    names = [r["algorithm"] for r in items]
    acc = [r["metrics"]["accuracy"] for r in items]
    prec = [r["metrics"]["precision"] for r in items]
    rec = [r["metrics"]["recall"] for r in items]
    f1s = [r["metrics"]["f1"] for r in items]

    x = np.arange(len(names))
    w = 0.2

    fig, ax = plt.subplots(figsize=(max(8, len(names) * 2.2), 5))
    ax.bar(x - 1.5 * w, acc, w, label="Accuracy", color="#4F81BD")
    ax.bar(x - 0.5 * w, prec, w, label="Precision", color="#C0504D")
    ax.bar(x + 0.5 * w, rec, w, label="Recall", color="#9BBB59")
    ax.bar(x + 1.5 * w, f1s, w, label="F1-score", color="#8064A2")

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Algorithm Performance Comparison")
    ax.legend(loc="upper right")
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()

def make_correlation_chart(corr_results):
    if not corr_results:
        return None

    features = [c["feature"] for c in corr_results]
    rs = [c["r"] for c in corr_results]

    fig, ax = plt.subplots(
        figsize=(max(7, len(features) * 0.5), max(4, len(features) * 0.45))
    )
    colors = ["#C0504D" if r < 0 else "#4F81BD" for r in rs]
    ax.barh(features, rs, color=colors)
    ax.set_xlabel("Pearson r")
    ax.set_title("Correlation with Target Variable")
    ax.axvline(0, color="grey", linewidth=0.8)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()

def generate_report(data_info, algo_results, corr_results, comparison_img, corr_img):
    doc = Document()
    style = doc.styles["Normal"]
    style.font.size = Pt(11)

    doc.add_heading("教育数据挖掘 — 分析报告", level=0)
    doc.add_heading("1. 数据概况", level=1)
    doc.add_paragraph(f"行数: {data_info['rows']}")
    doc.add_paragraph(f"列数: {data_info['cols']}")
    doc.add_paragraph(f"变量: {', '.join(data_info['columns'])}")
    doc.add_paragraph(f"因变量: {data_info['target']}")
    if data_info.get("id_col"):
        doc.add_paragraph(f"ID 列（已剔除）: {data_info['id_col']}")
    doc.add_paragraph(f"训练集比例: {data_info['train_ratio']}")
    
    doc.add_heading("2. 算法结果", level=1)
    for res in algo_results:
        doc.add_heading(res["algorithm"], level=2)
        doc.add_paragraph(f"参数: {res['params']}")

        if res.get("metrics"):
            m = res["metrics"]
            table = doc.add_table(rows=2, cols=4)
            table.style = "Light Grid Accent 1"
            for i, h in enumerate(["Accuracy", "Precision", "Recall", "F1"]):
                table.rows[0].cells[i].text = h
            for i, v in enumerate(
                [m["accuracy"], m["precision"], m["recall"], m["f1"]]
            ):
                table.rows[1].cells[i].text = str(v)
            doc.add_paragraph("")
        
        if res["algorithm"] == "Decision Tree":
            doc.add_paragraph("特征重要性排名:")
            for fi in res.get("feature_importance", []):
                doc.add_paragraph(
                    f"  {fi['feature']}: {fi['importance']}", style="List Bullet"
                )
            if res.get("splits"):
                doc.add_paragraph("关键分裂节点:")
                for s in res["splits"]:
                    doc.add_paragraph(
                        f"  {s['feature']} ≤ {s['threshold']}  (Gini={s['gini']})",
                        style="List Bullet",
                    )

        elif res["algorithm"] == "Logistic Regression":
            doc.add_paragraph(f"公式: {res.get('formula', '')}")
            doc.add_paragraph(f"截距 β₀ = {res.get('intercept')}")
            ct = res.get("coefficients", [])
            if ct:
                t = doc.add_table(rows=len(ct) + 1, cols=4)
                t.style = "Light Grid Accent 1"
                for i, h in enumerate(["Feature", "β", "OR (e^β)", "Direction"]):
                    t.rows[0].cells[i].text = h
                for i, c in enumerate(ct):
                    t.rows[i + 1].cells[0].text = c["feature"]
                    t.rows[i + 1].cells[1].text = str(c["beta"])
                    t.rows[i + 1].cells[2].text = str(c["OR"])
                    t.rows[i + 1].cells[3].text = c["direction"]

        elif res["algorithm"] == "KNN":
            doc.add_paragraph(f"K = {res.get('k', 5)}")
            doc.add_paragraph(f"距离度量: {res.get('distance_metric', 'euclidean')}")
            doc.add_paragraph(res.get("note", ""))

        elif res["algorithm"] == "Naive Bayes":
            doc.add_paragraph("各类别先验概率:")
            for p in res.get("priors", []):
                doc.add_paragraph(f"  {p['class']}: {p['prior']}", style="List Bullet")

        elif res["algorithm"] == "Association Rules":
            rules = res.get("rules", [])
            if rules:
                t = doc.add_table(rows=len(rules) + 1, cols=5)
                t.style = "Light Grid Accent 1"
                for i, h in enumerate(
                    ["Antecedent", "Consequent", "Support", "Confidence", "Lift"]
                ):
                    t.rows[0].cells[i].text = h
                for i, r in enumerate(rules):
                    t.rows[i + 1].cells[0].text = r["antecedent"]
                    t.rows[i + 1].cells[1].text = r["consequent"]
                    t.rows[i + 1].cells[2].text = str(r["support"])
                    t.rows[i + 1].cells[3].text = str(r["confidence"])
                    t.rows[i + 1].cells[4].text = str(r["lift"])
            else:
                doc.add_paragraph(res.get("note", "无规则"))

    if comparison_img:
        doc.add_heading("3. 算法性能对比图", level=1)
        img_bytes = base64.b64decode(comparison_img)
        doc.add_picture(io.BytesIO(img_bytes), width=Inches(5.8))
    
    doc.add_heading("4. 相关性分析", level=1)
    if corr_results:
        t = doc.add_table(rows=len(corr_results) + 1, cols=4)
        t.style = "Light Grid Accent 1"
        for i, h in enumerate(["Feature", "Pearson r", "p-value", "Significance"]):
            t.rows[0].cells[i].text = h
        for i, c in enumerate(corr_results):
            t.rows[i + 1].cells[0].text = c["feature"]
            t.rows[i + 1].cells[1].text = str(c["r"])
            t.rows[i + 1].cells[2].text = str(c["p_value"])
            t.rows[i + 1].cells[3].text = c["significance"]
    else:
        doc.add_paragraph("无数值型自变量可用于相关性分析。")

    if corr_img:
        img_bytes = base64.b64decode(corr_img)
        doc.add_picture(io.BytesIO(img_bytes), width=Inches(5.5))

    fname = f"教育数据挖掘报告_{uuid.uuid4().hex[:8]}.docx"
    fpath = os.path.join(UPLOAD_FOLDER, fname)
    doc.save(fpath)
    return fpath, fname

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "未上传文件"}), 400
    f = request.files["file"]
    if not f.filename.endswith(".csv"):
        return jsonify({"error": "仅支持 CSV 文件"}), 400
    try:
        df = _read_csv(f)
    except Exception as e:
        return jsonify({"error": f"读取 CSV 失败: {e}"}), 400

    uid = uuid.uuid4().hex
    path = os.path.join(UPLOAD_FOLDER, f"{uid}.csv")
    df.to_csv(path, index=False)

    return jsonify(
        {
            "uid": uid,
            "columns": df.columns.tolist(),
            "rows": len(df),
            "preview": df.head(5).to_dict(orient="records"),
        }
    )

@app.route("/analyze", methods=["POST"])
def analyze():
    payload = request.get_json()
    uid = payload.get("uid")
    selected_cols = payload.get("columns")  
    target_col = payload.get("target")
    id_col = payload.get("id_col")  
    algorithms = payload.get("algorithms", [])
    train_ratio = float(payload.get("train_ratio", 0.7))

    if not uid or not target_col or not algorithms:
        return jsonify({"error": "缺少必要参数"}), 400

    path = os.path.join(UPLOAD_FOLDER, f"{uid}.csv")
    if not os.path.exists(path):
        return jsonify({"error": "数据文件不存在，请重新上传"}), 400

    df = pd.read_csv(path)

    if selected_cols:
        keep = [c for c in selected_cols if c in df.columns]
        if target_col not in keep:
            keep.append(target_col)
        if id_col and id_col not in keep:
            keep.append(id_col)
        df = df[keep]

    if target_col not in df.columns:
        return jsonify({"error": f"因变量 '{target_col}' 不在数据中"}), 400

    try:
        X, y, feature_names, label_encoders, cat_cols, target_le = _preprocess(
            df, target_col, id_col
        )
    except Exception as e:
        return jsonify({"error": f"数据预处理失败: {e}\n{traceback.format_exc()}"}), 400

    unique_y = np.unique(y)
    if len(unique_y) < 2:
        return jsonify(
            {
                "error": "因变量只有 1 个类别，无法进行分类分析。请检查数据或选择其他因变量。"
            }
        ), 400

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, train_size=train_ratio, random_state=42, stratify=y
        )
    except Exception:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, train_size=train_ratio, random_state=42
        )

    results = []
    errors = []

    for alg in algorithms:
        try:
            if alg == "decision_tree":
                results.append(
                    run_decision_tree(
                        X_train, X_test, y_train, y_test, feature_names, target_le
                    )
                )
            elif alg == "logistic_regression":
                results.append(
                    run_logistic_regression(
                        X_train, X_test, y_train, y_test, feature_names, target_le
                    )
                )
            elif alg == "knn":
                results.append(
                    run_knn(X_train, X_test, y_train, y_test, feature_names, target_le)
                )
            elif alg == "naive_bayes":
                results.append(
                    run_naive_bayes(
                        X_train, X_test, y_train, y_test, feature_names, target_le
                    )
                )
            elif alg == "association_rules":
                results.append(run_association_rules(df, target_col, id_col))
        except Exception as e:
            errors.append({"algorithm": alg, "error": str(e)})

    corr = correlation_analysis(df, target_col, id_col)
    
    comparison_img = make_comparison_chart(results)
    corr_img = make_correlation_chart(corr)

    data_info = {
        "rows": len(df),
        "cols": len(df.columns),
        "columns": df.columns.tolist(),
        "target": target_col,
        "id_col": id_col,
        "train_ratio": train_ratio,
    }

    report_path, report_name = generate_report(
        data_info, results, corr, comparison_img, corr_img
    )

    return jsonify(
        {
            "data_info": data_info,
            "results": results,
            "errors": errors,
            "correlation": corr,
            "comparison_chart": comparison_img,
            "correlation_chart": corr_img,
            "report_file": report_name,
            "report_uid": os.path.basename(report_path),
        }
    )

@app.route("/download/<filename>")
def download(filename):
    path = os.path.join(UPLOAD_FOLDER, filename)
    if not os.path.exists(path):
        return "文件不存在", 404
    return send_file(path, as_attachment=True, download_name=filename)

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
