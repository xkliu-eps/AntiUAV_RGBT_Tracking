# -*- coding: utf-8 -*-
# =============================================================================
# KalmanFilter.py
# 供 DimpJoin 使用的几种递推估计器。
#
# 三个类的分工：
#   - KalmanFilter           8 维状态（x, y, w, h, vx, vy, vw, vh）的匀速模型
#                            卡尔曼滤波，带马氏距离异常值门限。当前 DimpJoin
#                            没有调用，保留备用。
#   - RLS                    11x2 输入 -> 2 维输出的递归最小二乘。当前 DimpJoin
#                            没有调用，保留备用。
#   - ScalarKalmanRegressor  一维输入到一维输出的线性模型 y = a * x + b 的在线
#                            卡尔曼回归。DimpJoin 的跨模态救援用的就是它：给一路
#                            最近若干帧的位置，预测另一路当前应该在哪。
# =============================================================================

import numpy as np
from scipy.linalg import solve, cho_factor, cho_solve
from scipy.stats import chi2


def mahalanobis_distance_kalman(residual, innovation_cov):
    """
    计算卡尔曼滤波中残差的马氏距离。

    参数:
        residual        : shape (d,)，观测残差 z - H @ x_pred
        innovation_cov  : shape (d, d)，创新协方差 S = H @ P @ H.T + R

    返回:
        dist_sq : float，马氏距离的平方（常用于卡方检验）
    """
    residual = np.asarray(residual).reshape(-1, 1)  # (d, 1)

    try:
        # 使用 Cholesky 分解求解 residual^T @ S^{-1} @ residual
        c, low = cho_factor(innovation_cov)
        sol = cho_solve((c, low), residual)  # S^{-1} @ residual
        dist_sq = float(residual.T @ sol)
    except np.linalg.LinAlgError:
        # 协方差不是正定时退化为伪逆
        inv_cov = np.linalg.pinv(innovation_cov)
        dist_sq = float(residual.T @ inv_cov @ residual)

    return dist_sq


class KalmanFilter:
    """bbox 的匀速模型卡尔曼滤波（状态 8 维，观测 4 维）。

    当前 DimpJoin 未使用，保留供之后接入。
    """

    def __init__(self):
        """初始化卡尔曼滤波核心参数"""
        dt = 1.0  # 帧间时间间隔（视频帧固定为1）

        # 1. 状态转移矩阵 F (8x8)：匀速模型
        self.F = np.array([
            [1, 0, 0, 0, dt, 0, 0, 0],
            [0, 1, 0, 0, 0, dt, 0, 0],
            [0, 0, 1, 0, 0, 0, dt, 0],
            [0, 0, 0, 1, 0, 0, 0, dt],
            [0, 0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 1]
        ])

        # 2. 观测矩阵 H (4x8)：仅观测 x, y, w, h
        self.H = np.array([
            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0]
        ])

        # 3. 过程噪声协方差 Q
        self.Q = np.eye(8) * 0.1

        # 4. 观测噪声协方差 R：检测器输出的噪声（可根据检测器精度调整）
        self.R = np.eye(4) * 10

        # 5. 状态协方差矩阵 P：初始不确定性大
        self.P = np.eye(8) * 1000.0

        # 6. 状态向量 x：初始化为全0
        self.x = np.zeros((8, 1))

    def _predict(self):
        return np.dot(self.F, self.x)

    def predict(self):
        """预测阶段：计算先验状态和先验协方差"""
        # 先验状态：x^- = F * x
        self.x = np.dot(self.F, self.x)
        # 先验协方差：P^- = F*P*F.T + Q
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q

        # 尺度的变化速度限制在上一帧的 0.5~2 倍之间，防止尺度突变
        self.x[2][0] = min(self.old_x[2] * 2, max(self.old_x[2] * 0.5, self.x[2][0]))
        self.x[3][0] = min(self.old_x[2] * 2, max(self.old_x[3] * 0.5, self.x[3][0]))
        return self.x

    def mahalanobis_distance_kalman(self, z):
        # 残差：y = z - H*x^-
        residual = z.reshape(-1, 1) - np.dot(self.H, self.x)
        S = self.H @ self.P @ self.H.T  # + R
        return mahalanobis_distance_kalman(residual, S)

    def is_in_mahalanobis(self, z, confidence=0.95):
        """
        判断残差是否为异常值（基于马氏距离 + 卡方检验）
        """
        residual = z.reshape(-1, 1) - np.dot(self.H, self.x)
        S = self.H @ self.P @ self.H.T + self.R
        d = residual.shape[0]
        mahal_sq = mahalanobis_distance_kalman(residual, S)
        threshold = chi2.ppf(confidence, df=d)
        return mahal_sq < threshold

    def update(self, z, ocur=False):
        """更新阶段：融合观测值，得到后验状态
        Args:
            z (np.array): 4x1 观测值，格式 [x, y, w, h]^T
            ocur (bool): 为 True 时只更新位置、不动速度分量
        """
        self.old_x = z
        # 用当前 bbox 的尺度动态改写噪声，让大目标允许更大的抖动
        for u, val in zip(range(4), [z[2], z[3], z[2], z[3]]):
            self.R[u, u] = val ** 0.5
            self.Q[u, u] = (val) ** 0.5
            self.Q[u + 4, u] = (val) ** 0.5

        # 残差：y = z - H*x^-
        y = z.reshape(-1, 1) - np.dot(self.H, self.x)

        # 卡尔曼增益计算：K = P^- * H.T * (H*P^-*H.T + R)^-1
        S = np.dot(np.dot(self.H, self.P), self.H.T) + self.R

        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))

        # 后验状态更新：x = x^- + K*y
        if ocur:
            self.x = self.x + np.dot(K, y) * ([[1]] * 4 + [[0]] * 4)
        else:
            self.x = self.x + np.dot(K, y)

        # 后验协方差更新（Joseph 形式，数值上更稳定）
        I = np.eye(self.F.shape[0])
        self.P = np.dot(np.dot(I - np.dot(K, self.H), self.P), (I - np.dot(K, self.H)).T) + np.dot(np.dot(K, self.R),
                                                                                                   K.T)

        return self.x[:, 0].tolist()

    def init_state(self, z):
        """初始化状态向量（首次检测到目标时调用）
        Args:
            z (np.array): 4x1 首次观测值 [x, y, w, h]^T
        """
        # 速度维度初始化为0
        self.x = np.array([z[0], z[1], z[2], z[3], 0, 0, 0, 0]).reshape(-1, 1)
        self.P = np.eye(8) * 1000.0  # 重置协方差
        self.old_x = z


class RLS:
    """11x2 输入、2 维输出的递归最小二乘。

    当前 DimpJoin 未使用，保留备用。
    """

    def __init__(self, lam=0.99, delta=50):
        """
        递归最小二乘法 (RLS) - 定制版：适配 11×2 维输入（22个特征）、2 维输出
        支持输入第一维小于 11 时，用第一行数据补全到 11 行
        """
        # 固化输入输出维度：11×2 输入 → 22 个特征，2 维输出
        self.n_inputs = 2 * 11  # 11*2 展平后的输入特征数
        self.n_outputs = 2  # 固定 2 维输出
        self.lam = np.clip(lam, 0.9, 1.0)  # 限制遗忘因子范围，提升稳定性

        # 增广输入维度（输入特征数 + 1 个全局偏置项）
        self.aug_dim = self.n_inputs + 1
        # 协方差矩阵 P：shape (aug_dim, aug_dim)
        self.P = delta * np.eye(self.aug_dim, dtype=np.float64)
        # 参数矩阵 Theta：shape (n_outputs, aug_dim)
        self.Theta = np.zeros((self.n_outputs, self.aug_dim), dtype=np.float64)
        # 缓存增益 K
        self._K = np.zeros((self.aug_dim, 1), dtype=np.float64)

    def _process_input_11x2(self, X):
        """
        专门处理 11×2 维输入（支持第一维 <11 时补全），生成标准化增广输入 phi
        补全规则：第一维不足 11 时，用现有数据的第一行填充，补至 11 行；第二维必须为 2
        """
        X_arr = np.asarray(X, dtype=np.float64)

        # 第一步：校验第二维必须为 2，这是核心格式要求
        if X_arr.ndim != 2 or X_arr.shape[1] != 2:
            raise ValueError(f"输入第二维错误！要求 2 列，当前输入形状为 {X_arr.shape}")

        # 第二步：处理第一维，不足 11 则用第一行补全，超过 11 则截取前 11 行
        n_rows = X_arr.shape[0]
        target_rows = 11

        if n_rows < target_rows:
            # 取第一行（保持 (1, 2) 形状），重复若干次补到 11 行，
            # 补的数据放在前面，保证时间顺序上仍是"由旧到新"
            first_row = X_arr[0:1, :]
            pad_rows = target_rows - n_rows
            pad_data = np.repeat(first_row, pad_rows, axis=0)
            X_padded = np.concatenate([pad_data, X_arr], axis=0)
        elif n_rows > target_rows:
            X_padded = X_arr[:target_rows, :]
        else:
            X_padded = X_arr

        # 第三步：展平 11×2 为 1 维向量（22 个元素），末尾拼上偏置项 1
        x_flat = X_padded.flatten()
        phi = np.concatenate([x_flat, np.array([1.0], dtype=np.float64)])

        # 转换为列向量，适配矩阵乘法
        return phi.reshape(-1, 1)

    def update(self, X_11x2, y_2d):
        """
        在线更新参数（输入支持第一维 <11 补全，输出 2 维，返回当前参数矩阵）
        """
        # 1. 处理输入（支持补全），生成增广输入 phi
        phi = self._process_input_11x2(X_11x2)

        # 2. 递归最小二乘更新
        denominator = self.lam + phi.T @ self.P @ phi
        K = (self.P @ phi) / denominator

        y_pred = self.Theta @ phi
        # 残差（2x1 向量）
        e = y_2d.reshape(-1, 1) - y_pred
        # 残差裁剪：超过 10 倍标准差的部分截掉，防止单个离群帧把参数带飞
        e_std = np.std(e) if np.std(e) > 1e-6 else 1.0
        e = np.clip(e, -10 * e_std, 10 * e_std)
        # 批量更新参数（无循环核心）
        self.Theta = self.Theta + e @ K.T
        self.P = (self.P - K @ phi.T @ self.P) / self.lam
        self.P = 0.5 * (self.P + self.P.T)

        return self.Theta

    def predict(self, X_11x2):
        """
        基于当前参数预测（输入支持第一维 <11 补全，返回 2 维预测结果）
        """
        phi = self._process_input_11x2(X_11x2)

        # 两个输出维度分别预测
        y_pred = []
        for i in range(self.n_outputs):
            theta_i = self.Theta[i, :].reshape(-1, 1)
            y_i_pred = float(theta_i.T @ phi)
            y_pred.append(y_i_pred)

        return np.array(y_pred)


class ScalarKalmanRegressor:
    """
    卡尔曼滤波器用于在线估计线性模型: y = a * x + b
    状态向量 theta = [a, b]^T

    实际用法是把"另一路最近 11 帧的某个坐标"当作 x，"这一路当前坐标"当作 y，
    在线拟合两者之间的线性关系，丢失时用它外推位置。名义上状态是 [a, b]，
    实际实现里带了 11 个输入 + 1 个偏置，相当于对最近 11 帧做一次带遗忘的
    加权最小二乘。
    """

    def __init__(self, Q_diag=(1e-4, 1), R=1e6, P0_scale=1e8, LAM=0.999):
        """
        初始化卡尔曼滤波器

        Args:
            Q_diag (tuple): 过程噪声协方差对角线 (q_a, q_b)
            R (float): 测量噪声方差
            P0_scale (float): 初始协方差矩阵缩放因子（P0 = P0_scale * I）
            LAM (float): 每步对协方差做的遗忘因子，1.0 表示完全遗忘旧信息
        """
        self.input_dim = 11
        Q_diag = [Q_diag[0]] * self.input_dim + [Q_diag[1]]

        self.theta = np.zeros(self.input_dim + 1, dtype=np.float64)  # 权重 + 偏置
        self.P = np.eye(self.input_dim + 1, dtype=np.float64) * P0_scale
        self.Q = np.diag(Q_diag).astype(np.float64)
        self.R = float(R)
        self.LAM = LAM
        self.cnt = 0

    def process(self, x):
        """把任意长度的输入整理成 12 维：不足 11 帧时用第一帧补齐，超出时取最后 11 帧。"""
        if len(x) < self.input_dim:
            pad_data = np.repeat(x[0], self.input_dim - len(x), axis=0)
            x = np.concatenate([pad_data, x], axis=0)
        elif len(x) > self.input_dim:
            x = x[-self.input_dim:]
        x = np.concatenate([x, np.array([1])])
        return x

    def update(self, x, y):
        """
        执行一次卡尔曼滤波更新

        Args:
            x : 输入序列（最近若干帧）
            y : 本帧的观测输出

        Returns:
            dict: 包含更新后的 theta, 预测值, 误差
        """
        phi = self.process(x)

        # 预测步
        theta_pred = self.theta.copy()

        # 前 10 帧不施加遗忘，让初始的权重先收敛下来
        if self.cnt > 10:
            P_pred = self.P / self.LAM + self.Q
        else:
            P_pred = self.P + self.Q
        self.cnt += 1

        # 更新步
        y_pred_prior = phi @ theta_pred
        e = y - y_pred_prior
        S = phi @ P_pred @ phi + self.R
        K = (P_pred @ phi) / S

        # 更新状态和协方差
        self.theta = theta_pred + K * e
        self.P = (np.eye(self.input_dim + 1) - np.outer(K, phi)) @ P_pred
        self.P = 0.5 * (self.P + self.P.T)  # 保证对称性

        # 后验预测
        y_pred_post = phi @ self.theta

        return {
            'theta': self.theta[0],
            'y_pred_prior': y_pred_prior,
            'y_pred_post': y_pred_post,
            'error_prior': e,
            'error_post': y - y_pred_post
        }

    def predict(self, x):
        """使用当前参数预测输出"""
        x = self.process(x)
        return np.dot(x, self.theta)

    def get_params(self):
        """返回当前参数"""
        return self.theta
