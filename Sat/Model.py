import csv
import numpy as np
from pathlib import Path
from sklearn.linear_model import LinearRegression
from tools import Metrics
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

class PGSP:
    # 价格与精度各 6 档（索引顺序：sat[price][acc]）。
    price_levels = [6, 5, 4, 3, 2, 1]
    acc_levels = [1, 2, 3, 4, 5, 6]

    @staticmethod
    # 检测 w 的分布情况，输出统计信息和异常值列表。
    def check_w_values(ws, name="w", top_k=10):
        ws = np.array(ws, dtype=float).reshape(-1)

        print("\n" + "=" * 60)
        print(f"{name} 检测结果")
        print("=" * 60)

        print(f"数量: {len(ws)}")
        print(f"min: {np.nanmin(ws):.6f}")
        print(f"max: {np.nanmax(ws):.6f}")
        print(f"mean: {np.nanmean(ws):.6f}")
        print(f"std: {np.nanstd(ws):.6f}")

        print("分位数:")
        for q in [0, 1, 5, 25, 50, 75, 95, 99, 100]:
            print(f"  {q}%: {np.nanpercentile(ws, q):.6f}")

        nan_idx = np.where(~np.isfinite(ws))[0]
        low_idx = np.where(ws < 0)[0]
        high_idx = np.where(ws > 1)[0]
        abnormal_idx = np.where((ws < 0) | (ws > 1) | (~np.isfinite(ws)))[0]

        print(f"NaN / inf 数量: {len(nan_idx)}")
        print(f"w < 0 数量: {len(low_idx)}")
        print(f"w > 1 数量: {len(high_idx)}")
        print(f"异常 w 总数: {len(abnormal_idx)}")

        if len(abnormal_idx) > 0:
            print(f"\n前 {min(top_k, len(abnormal_idx))} 个异常 w：")
            for idx in abnormal_idx[:top_k]:
                print(f"  user_id={idx + 1}, w={ws[idx]:.6f}, acc_weight={1 - ws[idx]:.6f}")

        print("=" * 60 + "\n")

        return abnormal_idx

    def __init__(self, pref, sats, n=100, iter=100, output_dir=None):
        print(f"Training PGSP on {n} users...")
        
        # 初始化每个用户的价格权重 w0（精度权重为 1 - w0）。
        w = [1/6 for i in range(n)]
        price_levels = PGSP.price_levels
        acc_levels = PGSP.acc_levels
        
        p = [[i, j] for i in price_levels for j in acc_levels] # 所有 (price, acc) 组合（共 36 点）。
        # print(f"Price-Acc combinations (total {len(p)}): {p}")
        
        # 全局回归参数：线性打分到满意度的映射。
        a1, a2 = 0, 1

        delta_records = []
        
        for t in range(iter):
            prev_w = np.array(w, dtype=float)
            # 第一步：用所有用户的 6x6 点拟合全局 a1/a2。
            x = [w[i] * l[0] + (1-w[i]) * l[1] for i in range(n) for l in p]
            y = [sats[i].sat[j][k] for i in range(n) for j in range(6) for k in range(6)]
            x, y = np.array(x).reshape((-1, 1)), np.array(y)
            model = LinearRegression().fit(x, y)
            a1, a2 = model.intercept_, model.coef_[0]

            if abs(a2) < 1e-8:
                raise ValueError(f"第 {t + 1} 轮 a2 过小，可能导致 w 计算异常：a2={a2}")

            for i in range(n):
                # 第二步：用该用户 6x6 矩阵拟合其权重 w[i]。
                x = [[price_levels[j] - acc_levels[k]] for j in range(6) for k in range(6)]
                y = [((sats[i].sat[j][k] - a1) / a2) - acc_levels[k] for j in range(6) for k in range(6)]
                x, y = np.array(x), np.array(y)
                model = LinearRegression(fit_intercept=False).fit(x, y)
                w[i] = float(model.coef_[0])



            # 计算 w 的变化量（平方差），用于监控收敛性。
            # 计算本轮所有用户的 w 变化
            curr_w = np.array(w, dtype=float)
            delta_all = np.abs(curr_w - prev_w)

            mean_delta = float(np.mean(delta_all))
            min_delta = float(np.min(delta_all))
            delta_records.append({
                "round": t + 1,
                "n": n,
                "iter": iter,
                "mean_delta": mean_delta,
                "min_delta": min_delta
            })
            
        # 保存 delta 文件
        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            delta_dir = output_dir / "delta_tests"
            delta_dir.mkdir(parents=True, exist_ok=True)
            deltas_path = delta_dir / f"users{n}_iter{iter}_w_deltas.csv"

            with open(deltas_path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "round",
                        "n",
                        "iter",
                        "mean_delta",
                        "min_delta"
                    ]
                )
                writer.writeheader()
                writer.writerows(delta_records)

            print(f"Delta file saved to: {deltas_path}")
        else:
            print("Warning: output_dir is None, delta file not saved.")
        print(f"w shape: {np.array(w).shape}")

        # 训练结束后，检测迭代得到的 w 是否合理
        trained_w = np.array(w, dtype=float)
        # PGSP.check_w_values(trained_w, name="训练阶段最终 w")
        
        
        # 学习 A：将偏好向量映射到用户权重 w（一列）。
        A = []
        x = []
        x = np.array([pref[i].vector for i in range(n)], dtype=float)
        y = np.array(w, dtype=float)

        model = LinearRegression(fit_intercept=True).fit(x, y)
        # print(f"A shape: {model.coef_.shape}, x shape: {x.shape}, y shape: {y.shape}")
        # A shape: (7,), x shape: (100, 7), y shape: (100,)
        A_intercept = float(model.intercept_)
        A = np.array(model.coef_, dtype=float)

        w_fit_raw = model.predict(x)
        w_fit_clip = np.clip(w_fit_raw, 0, 1)
        # print("*****")

        print("\n========== A 拟合质量检查 ==========")
        print("target w min/max/mean:",
            y.min(), y.max(), y.mean())
        print("raw fit w min/max/mean:",
            w_fit_raw.min(), w_fit_raw.max(), w_fit_raw.mean())
        print("clip fit w min/max/mean:",
            w_fit_clip.min(), w_fit_clip.max(), w_fit_clip.mean())

        print("raw fit w < 0 数量:", np.sum(w_fit_raw < 0))
        print("raw fit w > 1 数量:", np.sum(w_fit_raw > 1))

        print("A 拟合 R2:", r2_score(y, w_fit_raw))
        print("A 拟合 MAE:", mean_absolute_error(y, w_fit_raw))
        print("A 拟合 RMSE:", np.sqrt(mean_squared_error(y, w_fit_raw)))

        print("A_intercept:", A_intercept)
        print("A:", A)
        print("====================================\n")

        # 保存用于预测的参数。
        self.A_intercept = A_intercept
        self.A = A
        self.a1 = a1
        self.a2 = a2
        
        if output_dir:
            model_param_dir = output_dir / "model_params"
            model_param_dir.mkdir(parents=True, exist_ok=True)
            output_path = model_param_dir / f"ModelParam_users{n}_iter{iter}.csv"

            with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)

                header = ["a1", "a2", "A_intercept"] + [
                    f"A{i + 1}" for i in range(len(self.A))
                ]

                writer.writerow(header)
                writer.writerow([
                    self.a1,
                    self.a2,
                    self.A_intercept
                ] + list(self.A))

            print(f"Model parameter file saved to: {output_path}")
        else:
            print("Warning: output_dir is None, model parameter file not saved.")
            
    def predict(
        self,
        pref,
        sats,
        n=100,
        iter=100,
        param_dir=r"C:\Users\LENOVO\Desktop\项目源码\Computition-Offloading-and-Resource-Allocation-with-PPO20240310-main\Sat\param",
        save_dir=r"C:\Users\LENOVO\Desktop\项目源码\Computition-Offloading-and-Resource-Allocation-with-PPO20240310-main\Sat\predict_data"
    ):
        """
        根据当前用户数量 n 和指定 iter，自动读取对应的模型参数文件。

        参数文件命名格式：
            ModelParam_users{n}_iter{fixed_iter}.csv

        例如：
            n=100, fixed_iter=500
            自动读取 ModelParam_users100_iter500.csv
        """

        # =========================
        # 1. 根据 n 和 iter 构造参数文件路径
        # =========================

        param_dir = Path(param_dir)
        param_path = param_dir / "model_params" / f"ModelParam_users{n}_iter{iter}.csv"

        if not param_path.exists():
            available_files = sorted((param_dir / "model_params").glob("ModelParam_users*_iter*.csv"))
            available_names = [p.name for p in available_files]

            raise FileNotFoundError(
                f"没有找到对应的模型参数文件：{param_path}\n"
                f"当前 n={n}, iter={iter}\n"
                f"当前目录下已有参数文件：{available_names}"
            )

        print(f"正在读取模型参数文件：{param_path}")

        # =========================
        # 2. 读取训练好的参数
        # =========================
        with open(param_path, "r", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            row = next(reader, None)

        if not row:
            raise ValueError(f"{param_path.name} is empty or missing data row.")

        a1 = float(row[0])
        a2 = float(row[1])
        A_intercept = float(row[2])
        A = np.array([float(v) for v in row[3:]], dtype=float)

        pref_dim = len(pref[0].vector) if n > 0 else 0
        if len(A) != pref_dim:
            raise ValueError(
                f"模型参数 A 的维度与偏好向量维度不一致：A={len(A)}，"
                f"pref[0].vector={pref_dim}。请检查参数文件 {param_path}"
            )
        
        price_levels = PGSP.price_levels
        acc_levels = PGSP.acc_levels
        err = Metrics()

        preds = []
        trues = []

        # =========================
        # 3. 准备保存画图数据
        # =========================
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        prefix = f"users{n}_iter{iter}"

        prediction_rows = []
        preference_error_rows = []
        dos_rows = []

        # =========================
        # 4. 计算每个偏好维度的均值
        # =========================
        vector_len = len(pref[0].vector) if n > 0 else 0
        mean = [0 for _ in range(vector_len)]

        for i in range(vector_len):
            for p in pref:
                mean[i] += p.vector[i] / n

        y = [[] for _ in range(vector_len * 2)]
        DoS = [[] for _ in range(10)]
        ws = []

        # =========================
        # 5. 逐个用户预测
        # =========================
        for i in range(n):
            w = float(A_intercept + np.dot(pref[i].vector, A))
            ws.append(w)

            true = np.array(sats[i].sat, dtype=float)

            # 注意：这里要用 float，否则预测值小数会被截断
            pred = np.zeros((6, 6), dtype=float)

            for j in range(6):
                for k in range(6):
                    pred[j][k] = a1 + a2 * (
                        w * price_levels[j] + (1 - w) * acc_levels[k]
                    )

            # 如果满意度经过标准化，可以在这里反标准化
            true = sats[i].scaler.inverse_transform(true)
            pred = sats[i].scaler.inverse_transform(pred)

            err.fit(pred, true)

            pred_flat = pred.flatten()
            true_flat = true.flatten()
            error_flat = pred_flat - true_flat

            # =========================
            # 6. 保存真实值、预测值、误差
            # =========================
            for idx, (p_val, t_val, e_val) in enumerate(zip(pred_flat, true_flat, error_flat)):
                price_idx = idx // 6
                acc_idx = idx % 6

                preds.append(float(p_val))
                trues.append(float(t_val))

                prediction_rows.append([
                    i + 1,
                    price_idx + 1,
                    acc_idx + 1,
                    price_levels[price_idx],
                    acc_levels[acc_idx],
                    w,
                    float(p_val),
                    float(t_val),
                    float(e_val)
                ])

            # =========================
            # 7. 保存偏好维度高低分组下的误差
            # =========================
            for j in range(vector_len):
                if pref[i].vector[j] <= mean[j]:
                    group_name = "low"
                    group_idx = j * 2
                else:
                    group_name = "high"
                    group_idx = j * 2 + 1

                for e_val in error_flat:
                    y[group_idx].append(float(e_val))

                    preference_error_rows.append([
                        i + 1,
                        j + 1,
                        group_name,
                        float(pref[i].vector[j]),
                        float(mean[j]),
                        float(e_val)
                    ])

            # =========================
            # 8. 保存 DoS 分桶数据
            # =========================
            for p_val, t_val in zip(pred_flat, true_flat):
                true_bucket = min(10, max(1, int(t_val + 0.5)))
                clipped_pred = min(10, max(1, float(p_val)))

                DoS[true_bucket - 1].append(clipped_pred)

                dos_rows.append([
                    i + 1,
                    true_bucket,
                    float(t_val),
                    float(p_val),
                    clipped_pred
                ])


        PGSP.check_w_values(ws, name="预测阶段最终 w")
        # =========================
        # 9. 计算误差指标
        # =========================
        mae, mse, rmse, mape, mspe = err.metrics()

        print("mae:{}, mse:{}, rmse:{}, mape:{}, mspe:{}".format(
            mae, mse, rmse, mape, mspe
        ))
        err.show()

        # =========================
        # 10. 保存 CSV 文件
        # =========================
        prediction_csv = save_dir / f"{prefix}_prediction_points.csv"
        with open(prediction_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([
                "user_id",
                "price_index",
                "acc_index",
                "price_level",
                "acc_level",
                "w",
                "pred",
                "true",
                "error"
            ])
            writer.writerows(prediction_rows)

        preference_error_csv = save_dir / f"{prefix}_preference_error_groups.csv"
        with open(preference_error_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([
                "user_id",
                "preference_dim",
                "group",
                "preference_value",
                "preference_mean",
                "error"
            ])
            writer.writerows(preference_error_rows)

        dos_csv = save_dir / f"{prefix}_dos_distribution.csv"
        with open(dos_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([
                "user_id",
                "true_bucket",
                "true",
                "pred",
                "clipped_pred"
            ])
            writer.writerows(dos_rows)

        metrics_csv = save_dir / f"{prefix}_metrics.csv"
        with open(metrics_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([
                "n",
                "iter",
                "a1",
                "a2",
                "mae",
                "mse",
                "rmse",
                "mape",
                "mspe",
                "param_file"
            ])
            writer.writerow([
                n,
                iter,
                a1,
                a2,
                mae,
                mse,
                rmse,
                mape,
                mspe,
                param_path.name
            ])

        print(f"预测点数据已保存到：{prediction_csv}")
        print(f"偏好分组误差数据已保存到：{preference_error_csv}")
        print(f"DoS 分桶数据已保存到：{dos_csv}")
        print(f"误差指标数据已保存到：{metrics_csv}")

        return preds, trues, y, DoS
