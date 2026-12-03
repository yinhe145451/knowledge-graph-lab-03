import argparse
import json
import random
import re
from pathlib import Path

import numpy as np

DEMO = (
    "记者李明在北京采访了腾讯公司董事长马化腾，随后到故宫参观。"
    "当晚，采访团队整理了现场录音和笔记，并讨论了电影《流浪地球》与小说《三体》在叙事上的异同。"
)


def read_data(path):
    records = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            text = item["text"]
            tags = ["O"] * len(text)
            gold = set()
            for category, entities in item["label"].items():
                for entity, spans in entities.items():
                    for start, end in spans:
                        if not 0 <= start <= end < len(text) or text[start:end + 1] != entity:
                            raise ValueError(f"{path}:{line_number}: invalid span")
                        gold.add((start, end, category))
            for start, end, category in sorted(gold, key=lambda span: (span[0] - span[1], span)):
                if all(tag == "O" for tag in tags[start:end + 1]):
                    tags[start:end + 1] = [f"B-{category}"] + [f"I-{category}"] * (end - start)
            if text:
                records.append((text, tags, gold))
    return records


def log_normalize(counts, axis):
    probabilities = counts / counts.sum(axis=axis, keepdims=True)
    result = np.full(counts.shape, -np.inf)
    return np.log(probabilities, out=result, where=probabilities > 0)


class HMM:
    def __init__(self, records, categories, alpha=0.01):
        self.tags = ["O"] + [f"{prefix}-{kind}" for kind in categories for prefix in ("B", "I")]
        indices = {tag: index for index, tag in enumerate(self.tags)}
        self.vocab = {char: index for index, char in enumerate(
            sorted({char for text, _, _ in records for char in text}), 1
        )}
        size = len(self.tags)
        initial = np.full(size, alpha)
        transitions = np.full((size, size), alpha)
        emissions = np.full((size, len(self.vocab) + 1), alpha)
        for destination, tag in enumerate(self.tags):
            if tag.startswith("I-"):
                initial[destination] = 0
                for source, previous in enumerate(self.tags):
                    if previous not in (tag, "B" + tag[1:]):
                        transitions[source, destination] = 0
        for text, tags, _ in records:
            states = [indices[tag] for tag in tags]
            chars = [self.vocab[char] for char in text]
            initial[states[0]] += 1
            np.add.at(transitions, (states[:-1], states[1:]), 1)
            np.add.at(emissions, (states, chars), 1)
        self.initial = log_normalize(initial, 0)
        self.transitions = log_normalize(transitions, 1)
        self.emissions = log_normalize(emissions, 1)

    def predict(self, text):
        if not text:
            return []
        chars = [self.vocab.get(char, 0) for char in text]
        scores = self.initial + self.emissions[:, chars[0]]
        pointers = []
        for char in chars[1:]:
            candidates = scores[:, None] + self.transitions
            previous = candidates.argmax(axis=0)
            pointers.append(previous)
            scores = candidates[previous, np.arange(len(self.tags))] + self.emissions[:, char]
        state = int(scores.argmax())
        path = [state]
        for previous in reversed(pointers):
            state = int(previous[state])
            path.append(state)
        return [self.tags[index] for index in reversed(path)]


def entities(tags):
    spans = set()
    start = 0
    category = None
    for index, tag in enumerate([*tags, "O"]):
        if category is not None and tag == f"I-{category}":
            continue
        if category is not None:
            spans.add((start, index - 1, category))
        start = index
        category = tag[2:] if tag.startswith("B-") else None
    return spans


def evaluate(model, records):
    hits = predicted = gold = 0
    for text, _, expected in records:
        actual = entities(model.predict(text))
        hits += len(actual & expected)
        predicted += len(actual)
        gold += len(expected)
    return {
        "tp": hits, "predicted": predicted, "gold": gold,
        "precision": hits / predicted if predicted else 0,
        "recall": hits / gold if gold else 0,
        "f1": 2 * hits / (predicted + gold) if predicted + gold else 0,
    }


def main():
    parser = argparse.ArgumentParser(description="字级 HMM 中文命名实体识别")
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--text", default=DEMO)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "运行结果.json")
    args = parser.parse_args()
    training = read_data(args.data / "train.json")
    validation = read_data(args.data / "dev.json")
    categories = sorted({tag[2:] for _, tags, _ in training for tag in tags if tag != "O"})
    random.Random(42).shuffle(training)
    results = {"validation_size": len(validation), "overlapping_train_spans_dropped": sum(len(gold - entities(tags)) for _, tags, gold in training), "categories": categories, "runs": []}
    for records in (training[:1000], training):
        model = HMM(records, categories)
        results["runs"].append({"size": len(records), **evaluate(model, validation)})
    tags = model.predict(args.text)
    results.update({
        "text": args.text, "han_count": len(re.findall(r"[\u3400-\u9fff]", args.text)),
        "entities": [
            {"text": args.text[start:end + 1], "type": kind, "start": start, "end": end}
            for start, end, kind in sorted(entities(tags))
        ],
        "character_tags": list(zip(args.text, tags)),
    })
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"验证集：{len(validation)} 条")
    for run in results["runs"]:
        print(f"训练集：{run['size']:5} 条  P={run['precision']:.2%}  "
              f"R={run['recall']:.2%}  F1={run['f1']:.2%}")
    print(f"演示文本（{results['han_count']} 个汉字）：{args.text}")
    for item in results["entities"]:
        print(f"  {item['text']}  {item['type']}  [{item['start']}, {item['end']}]")
    print(f"完整结果：{args.output}")


if __name__ == "__main__":
    main()
