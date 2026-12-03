# 知识图谱实验三：基于 HMM 的命名实体识别

用字符级 BIO 标注训练隐马尔可夫模型，通过 Viterbi 解码识别实体。比较 1,000 条和全量 10,748 条训练样本在同一验证集上的实体级指标。

## 运行

安装 Python 3，并在仓库目录执行以下命令。

从 [CLUENER2020 官方项目](https://github.com/CLUEbenchmark/CLUENER2020) 获取数据，也可直接下载[官方数据 ZIP](https://storage.googleapis.com/cluebenchmark/tasks/cluener_public.zip)。解压后把 train.json 和 dev.json 放到仓库下的 data/ 目录，或通过 --data 指定目录。

```sh
python -m pip install -r requirements.txt
python hmm_ner.py
```

## 许可证

仓库代码采用 MIT 许可证，详见 [LICENSE](LICENSE)。
