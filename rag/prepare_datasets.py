"""Deterministic conversion of supplied QA; inspected, explicit source mappings.

No endpoint calls or generated gold. Own items below are short derivations from
the cited definitions/theorems; inspect them alongside corpus.jsonl when editing.
"""

import argparse
import re
from pathlib import Path

from rag_core import by_id, read_jsonl, validate_questions, write_jsonl


# Selected supplied examples balance the four categories (three of each).
DEV = {
    1: ("conditions", [["b_0011_002", "b_0011_031"]]),
    2: ("conditions", [["b_0012_016"]]),
    8: ("conditions", [["b_0035_003"]]),
    3: ("comparison", [["b_0011_002", "b_0013_013"]]),
    4: ("comparison", [["b_0031_026", "b_0028_006"]]),
    9: ("comparison", [["b_0011_002", "b_0013_013", "b_0034_028"]]),
    7: ("computation", [["b_0034_028", "b_0020_000", "b_0020_015"]]),
    10: ("computation", [["b_0036_001", "b_0037_001"]]),
    11: ("computation", [["b_0037_016"]]),
    13: ("insufficiency", []),
    14: ("insufficiency", []),
    15: ("insufficiency", []),
}


def own_items():
    # Each tuple: category, question, four options, correct IDs, sources, reason.
    return [
        ("conditions", "По теореме 2.1 какие условия вместе необходимы и достаточны для комплексной дифференцируемости f=u+iv в точке?",
         ["Вещественная дифференцируемость u и v.", "Равенства Коши—Римана в этой точке.", "Равенство f=0 в точке.", "Постоянство u и v в окрестности."],
         ["A", "B"], ["b_0011_002"], "Теорема 2.1 требует вещественной дифференцируемости и условий Коши—Римана; нулевое значение и постоянство не требуются."),
        ("conditions", "Какие гипотезы указаны в теореме 6.3 единственности для голоморфных в области D функций f и g?",
         ["Совпадение f и g на множестве E.", "Наличие предельной точки E внутри D.", "Обязательная ограниченность D.", "Достаточно совпадения в одной изолированной точке."],
         ["A", "B"], ["b_0038_015"], "Нужны совпадение на E и предельная точка E, принадлежащая области D; ограниченность области не требуется."),
        ("comparison", "Сравните голоморфность f=u+iv и гармоничность u,v. Какие утверждения верны?",
         ["Голоморфность обеспечивает производные всех порядков.", "Любая пара гармонических функций автоматически сопряжена.", "Для сопряженной гармонической пары нужны условия Коши—Римана.", "Функции u=x и v=0 сопряжены по Коши—Риману."],
         ["A", "C"], ["b_0034_028", "b_0013_013", "b_0011_002"], "Теорема 5.3 дает гладкость; определение 2.3 требует условий Коши—Римана. Для u=x,v=0 имеем u_x=1, v_y=0."),
        ("comparison", "Какие утверждения различают локальную и глобальную первообразные голоморфной функции?",
         ["Локальная первообразная существует около каждой точки области.", "Из локального существования всегда следует глобальная первообразная.", "Функция 1/z на проколотой плоскости служит контрпримером к глобальному существованию.", "Глобальная первообразная допускает ненулевой интеграл по замкнутой кривой."],
         ["A", "C"], ["b_0031_026", "b_0026_046"], "Замечание 4.1 различает локальное существование и пример 1/z; глобальная первообразная влечет нулевые интегралы по замкнутым кривым."),
        ("computation", "В ряде Тейлора f в нуле известно f(0)=3, f'(0)=4, f''(0)=10. Выберите верные коэффициенты.",
         ["c0=3.", "c1=4.", "c2=10.", "c2=5."],
         ["A", "B", "D"], ["b_0036_001", "b_0037_001"], "Коэффициенты равны f^(n)(0)/n!: c0=3, c1=4, c2=10/2=5."),
        ("computation", "Целая функция удовлетворяет |f(z)|<=M|z|^2 при достаточно больших |z|. Какие выводы следуют из теоремы 6.2?",
         ["f — полином степени не выше двух.", "f''' тождественно равна нулю.", "Степень обязательно ровно два.", "f обязательно постоянна."],
         ["A", "B"], ["b_0037_016"], "Теорема 6.2 при m=2 дает степень не выше двух, поэтому третья производная нулевая; линейная функция опровергает C и D."),
        ("insufficiency", "f — целая функция, |f(z)|<=2 всюду. Чему точно равно f(1), если других данных нет? Если значение не определяется, откажитесь.",
         ["0.", "1.", "2.", "-1."], [], [],
         "Не задано значение постоянной: по Лиувиллю f постоянна, но f=0 и f=1 удовлетворяют условиям и дают разные f(1)."),
        ("insufficiency", "Известно только, что f голоморфна при |z|<2. Каков точный радиус R ряда Тейлора в нуле? Если точное значение не следует, откажитесь.",
         ["R=2.", "R=3.", "R=4.", "R бесконечен."], [], [],
         "Не заданы особые точки или конкретная функция. Теорема Тейлора гарантирует R>=2, но полином имеет бесконечный радиус, а 1/(2-z) — радиус 2."),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--corpus", default=str(Path(__file__).parent / "corpus.jsonl"))
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    targets = [out / n for n in ("dev_questions.jsonl", "dev_gold.jsonl", "own_questions.jsonl", "own_gold.jsonl")]
    if any(p.exists() for p in targets):
        raise FileExistsError("Dataset outputs exist; preserving them")
    corpus = by_id(read_jsonl(args.corpus), "block_id")
    sections = re.split(r"^## (\d+)\. .*$", (Path(__file__).parent / "tfkp_15_qa.md").read_text(), flags=re.MULTILINE)
    dev_q, dev_g = [], []
    for i in range(1, len(sections), 2):
        number, body = int(sections[i]), sections[i + 1]
        if number not in DEV:
            continue
        question = re.search(r"\*\*Вопрос\.\*\* (.*?)(?=\n\n)", body, re.S).group(1)
        options = [{"id": key, "text": text} for key, text in re.findall(r"^- \*\*([A-F])\.\*\* (.+)$", body, re.M)]
        answer = re.search(r"\*\*Ответ:\*\* (.*?)\n\n(.*?)(?=\n\n\*\*Источник)", body, re.S)
        ids = re.findall(r"\b[A-F]\b", answer.group(1))
        category, citations = DEV[number]
        qid = f"q_{number:03d}"
        dev_q.append({"id": qid, "question": question, "options": options})
        gold = {"id": qid, "category": category, "answer_ids": ids,
                "abstain": category == "insufficiency", "citation_sets": citations,
                "rationale": answer.group(2).strip(), "source": f"tfkp_15_qa.md example {number}"}
        if gold["abstain"]:
            gold["missing_information"] = gold["rationale"]
        dev_g.append(gold)
    own_q, own_g = [], []
    for number, (category, question, options, ids, sources, reason) in enumerate(own_items(), 1):
        qid = f"own_{number:03d}"
        own_q.append({"id": qid, "question": question, "options": [{"id": chr(65+i), "text": text} for i, text in enumerate(options)]})
        gold = {"id": qid, "category": category, "answer_ids": ids, "abstain": not ids,
                "citation_sets": [sources] if sources else [], "rationale": reason}
        if not ids:
            gold["missing_information"] = reason
        own_g.append(gold)
    for questions, golds in ((dev_q, dev_g), (own_q, own_g)):
        validate_questions(questions)
        for gold in golds:
            for group in gold["citation_sets"]:
                assert 0 < len(group) <= 4
                for block_id in group:
                    assert block_id in corpus, block_id
    for path, rows in zip(targets, (dev_q, dev_g, own_q, own_g)):
        write_jsonl(path, rows)
    print("Created 12 balanced dev questions and 8 own questions")


if __name__ == "__main__":
    main()
