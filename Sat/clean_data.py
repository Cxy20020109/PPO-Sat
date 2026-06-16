import argparse  # 命令行参数解析
from pathlib import Path  # 路径处理

import pandas as pd  # 数据读取与保存


def select_columns_25_to_74(df):  # 仅保留第 25-74 列
	"""按列位置保留第 60-74 列（1-based）。"""
	start_idx = 60
	end_idx = 74
	return df.iloc[:, start_idx:end_idx].copy()


def to_numeric_rows(df):  # 强制每行数值化
	"""将所有单元格转为数值，无法转换的置为 NaN。"""
	return df.apply(pd.to_numeric, errors="coerce")


def print_first_row_with_columns(df):  # 输出列名 + 第一行数据
	"""按“列名: 值”格式打印第一行。"""
	if df.empty:
		print("<empty>")
		return
	row = df.iloc[0]
	for col in df.columns:
		print(f"{col}: {row[col]}")


def main():  # 程序入口
	parser = argparse.ArgumentParser(description="Keep columns 25-74 and save numeric rows")
	parser.add_argument(
		"--input",
		type=str,
		default=str(Path(__file__).parent / "data" / "user_perference_questionnaire.csv"),
		help="Input CSV path",
	)
	parser.add_argument(
		"--output",
		type=str,
		default=str(Path(__file__).parent / "data"/ "preference_Questionnaire.csv"),
		help="Output CSV path",
	)
	args = parser.parse_args()

	input_path = Path(args.input)
	output_path = Path(args.output)

	df = pd.read_csv(input_path, encoding="utf-8-sig")
	df = df.head(100)
	filtered = select_columns_25_to_74(df)
	numeric = to_numeric_rows(filtered)
	print_first_row_with_columns(numeric)

	output_path.parent.mkdir(parents=True, exist_ok=True)
	numeric.to_csv(output_path, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
	main()
