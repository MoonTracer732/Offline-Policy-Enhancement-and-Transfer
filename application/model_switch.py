import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class MLP(nn.Module):
    def __init__(self, input_dim):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, 16)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(16, 8)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(8, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.fc3(x)
        x = self.sigmoid(x)
        return x


######## under assumption 1 ,se estimator,use only one dataset to learn the optimal policy of the source dataset
class Model_policy1_sw(nn.Module):
    def __init__(self, input_dim):
        super(Model_policy1_sw, self).__init__()
        self.model = MLP(input_dim)

    def fit(self, x, a, g, y, q, p, s ,e, r0, mu1, mu0, N, num_epoch=1000, batch_size=128, lr=0.01, tol=1e-4, h_mu0_X=None, h_prime_mu0_X=None):
                    # (self, x, a, g, y, q, mu1, mu0, e, N, num_epoch=1000, batch_size=64, lr=0.01, tol=1e-4):
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.model.to(device)

        last_loss = 1e9
        early_stop = 0
        for epoch in range(num_epoch):
            all_idx = np.arange(N)
            total_batch = N // batch_size
            np.random.shuffle(all_idx)
            epoch_loss = 0

            for idx in range(total_batch):
                selected_idx = all_idx[batch_size * idx:(idx + 1) * batch_size]
                x_batch = torch.Tensor(x[selected_idx]).to(device).float()
                a_batch = torch.Tensor(a[selected_idx]).reshape(-1,1).to(device)
                g_batch = torch.Tensor(g[selected_idx]).reshape(-1,1).to(device)
                y_batch = torch.Tensor(y[selected_idx]).reshape(-1,1).to(device)
                mu0_batch = torch.Tensor(mu0[selected_idx]).reshape(-1,1).to(device)
                mu1_batch = torch.Tensor(mu1[selected_idx]).reshape(-1,1).to(device)
                e_batch = torch.Tensor(e[selected_idx]).reshape(-1,1).to(device)
                # s_batch = torch.Tensor(s[selected_idx]).reshape(-1,1).to(device)
                # p_batch = torch.Tensor(p[selected_idx]).reshape(-1,1).to(device)

                pred = self.model(x_batch)
                indicator = (e_batch >= 0.15).float()

                loss1 = -torch.mean(
                    indicator * ((g_batch / q) * ((pred * a_batch * (y_batch - mu1_batch)) / e_batch)) \
                    + indicator *((g_batch / q) * (((1 - pred) * (1 - a_batch) * (y_batch - mu0_batch)) / (1 - e_batch))) \
                    + ((g_batch / q) * (pred * mu1_batch + (1 - pred) * mu0_batch)))

                optimizer.zero_grad()
                loss1.backward()
                optimizer.step()

                epoch_loss += loss1.item()

            if epoch_loss > last_loss - tol:
                if early_stop > 10:
                    break
                early_stop += 1

            last_loss = epoch_loss

    def predict(self, X):
        X = torch.Tensor(X).to(device)
        y = self.model(X).detach().cpu().numpy().reshape(-1,1)
        return y




######## under assumption 1-2 ,se estimator, use two datasets to learn the optimal policy of the source dataset
class Model_policy2_sw(nn.Module):
    def __init__(self, input_dim):
        super(Model_policy2_sw, self).__init__()
        self.model = MLP(input_dim)

    def fit(self, x, a, g, y, q,p, s, e, r0, mu1, mu0, N, num_epoch=1000, batch_size=128, lr=0.01, tol=1e-4, h_mu0_X=None, h_prime_mu0_X=None):
        # (self, x, a, g, y, q, mu1, mu0, e, s, p, N, num_epoch=1000, batch_size=64, lr=0.01, tol=1e-4):
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.model.to(device)

        last_loss = 1e9
        early_stop = 0
        for epoch in range(num_epoch):
            all_idx = np.arange(N)
            total_batch = N // batch_size
            np.random.shuffle(all_idx)
            epoch_loss = 0

            for idx in range(total_batch):
                selected_idx = all_idx[batch_size * idx:(idx + 1) * batch_size]
                x_batch = torch.Tensor(x[selected_idx]).to(device).float()
                a_batch = torch.Tensor(a[selected_idx]).reshape(-1,1).to(device)
                g_batch = torch.Tensor(g[selected_idx]).reshape(-1,1).to(device)
                y_batch = torch.Tensor(y[selected_idx]).reshape(-1,1).to(device)
                mu0_batch = torch.Tensor(mu0[selected_idx]).reshape(-1,1).to(device)
                mu1_batch = torch.Tensor(mu1[selected_idx]).reshape(-1,1).to(device)
                e_batch = torch.Tensor(e[selected_idx]).reshape(-1,1).to(device)
                s_batch = torch.Tensor(s[selected_idx]).reshape(-1,1).to(device)
                p_batch = torch.Tensor(p[selected_idx]).reshape(-1,1).to(device)



                pred = self.model(x_batch)
                indicator = (e_batch >= 0.15).float()

                loss2 = -torch.mean(
                    indicator *((s_batch / q) * ((pred * g_batch * a_batch * (y_batch - mu1_batch)) / p_batch)) \
                    + indicator *((s_batch / q) * (((1 - pred) * (1 - a_batch) * (y_batch - mu0_batch)) / (1 - p_batch))) \
                    + ((g_batch / q) * (pred * mu1_batch + (1 - pred) * mu0_batch)))

                optimizer.zero_grad()
                loss2.backward()
                optimizer.step()

                epoch_loss += loss2.item()

            if epoch_loss > last_loss - tol:
                if early_stop > 10:
                    break
                early_stop += 1

            last_loss = epoch_loss

    def predict(self, X):
        X = torch.Tensor(X).to(device)
        y = self.model(X).detach().cpu().numpy().reshape(-1,1)
        return y


######## under assumption 1,3, se estimator,introducing variance ratio, use two datasets to learn the optimal policy of the source dataset
class Model_policy3_sw(nn.Module):
    def __init__(self, input_dim):
        super(Model_policy3_sw, self).__init__()
        self.model = MLP(input_dim)

    def fit(self, x, a, g, y, q,p, s ,e, r0, mu1, mu0, N, num_epoch=1000, batch_size=128, lr=0.01, tol=1e-4, h_mu0_X=None, h_prime_mu0_X=None):
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.model.to(device)

        last_loss = 1e9
        early_stop = 0
        for epoch in range(num_epoch):
            all_idx = np.arange(N)
            total_batch = N // batch_size
            np.random.shuffle(all_idx)
            epoch_loss = 0

            for idx in range(total_batch):
                selected_idx = all_idx[batch_size * idx:(idx + 1) * batch_size]
                x_batch = torch.Tensor(x[selected_idx]).to(device).float()
                a_batch = torch.Tensor(a[selected_idx]).reshape(-1,1).to(device)
                g_batch = torch.Tensor(g[selected_idx]).reshape(-1,1).to(device)
                y_batch = torch.Tensor(y[selected_idx]).reshape(-1,1).to(device)
                mu0_batch = torch.Tensor(mu0[selected_idx]).reshape(-1,1).to(device)
                mu1_batch = torch.Tensor(mu1[selected_idx]).reshape(-1,1).to(device)
                e_batch = torch.Tensor(e[selected_idx]).reshape(-1,1).to(device)
                s_batch = torch.Tensor(s[selected_idx]).reshape(-1,1).to(device)
                r0_batch = torch.Tensor(r0[selected_idx]).reshape(-1,1).to(device)

                pw1_batch = e_batch * s_batch
                pw0_batch = (1-e_batch) * s_batch + (1-s_batch) * r0_batch

                pred = self.model(x_batch)
                indicator = (pw1_batch >= 0.15).float()

                loss3 = -torch.mean(
                    indicator *((g_batch*s_batch / q) * ((pred * a_batch * (y_batch - mu1_batch)) / pw1_batch)) \
                    + indicator *((g_batch*s_batch / q) * (((1 - pred) * (1 - a_batch) * (y_batch - mu0_batch)) / pw0_batch)) \
                    + indicator *(((1-g_batch)*s_batch / q) * (((1 - pred) * (1 - a_batch) * (y_batch - mu0_batch)*r0_batch) / pw0_batch)) \
                    + ((g_batch / q) * (pred * mu1_batch + (1 - pred) * mu0_batch)))

                optimizer.zero_grad()
                loss3.backward()
                optimizer.step()

                epoch_loss += loss3.item()

            if epoch_loss > last_loss - tol:
                if early_stop > 10:
                    break
                early_stop += 1

            last_loss = epoch_loss

    def predict(self, X):
        X = torch.Tensor(X).to(device)
        y = self.model(X).detach().cpu().numpy().reshape(-1,1)
        return y


######## under assumption 1,4 ,se estimator, use two datasets to learn the optimal policy of the target dataset
class Model_policy4_sw(nn.Module):
    def __init__(self, input_dim):
        super(Model_policy4_sw, self).__init__()
        self.model = MLP(input_dim)

    def fit(self, x, a, g, y, q,p, s ,e, r0, mu1, mu0, N, num_epoch=1000, batch_size=128, lr=0.01, tol=1e-4, h_mu0_X=None, h_prime_mu0_X=None):
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.model.to(device)

        last_loss = 1e9
        early_stop = 0
        for epoch in range(num_epoch):
            all_idx = np.arange(N)
            total_batch = N // batch_size
            np.random.shuffle(all_idx)
            epoch_loss = 0

            for idx in range(total_batch):
                selected_idx = all_idx[batch_size * idx:(idx + 1) * batch_size]
                x_batch = torch.Tensor(x[selected_idx]).to(device).float()
                a_batch = torch.Tensor(a[selected_idx]).reshape(-1,1).to(device)
                g_batch = torch.Tensor(g[selected_idx]).reshape(-1,1).to(device)
                y_batch = torch.Tensor(y[selected_idx]).reshape(-1,1).to(device)
                mu0_batch = torch.Tensor(mu0[selected_idx]).reshape(-1,1).to(device)
                mu1_batch = torch.Tensor(mu1[selected_idx]).reshape(-1,1).to(device)
                e_batch = torch.Tensor(e[selected_idx]).reshape(-1,1).to(device)
                s_batch = torch.Tensor(s[selected_idx]).reshape(-1,1).to(device)
                r0_batch = torch.Tensor(r0[selected_idx]).reshape(-1,1).to(device)
                h_mu0_batch = torch.Tensor(h_mu0_X[selected_idx]).reshape(-1,1).to(device)

                h_prime_arr = np.asarray(h_prime_mu0_X)
                if h_prime_arr.size == 1:
                    h_prime_selected = np.full((len(selected_idx), 1), float(h_prime_arr.item()))
                else:
                    h_prime_selected = h_prime_arr[selected_idx].reshape(-1,1)
                h_prime_selected = np.clip(h_prime_selected, 1e-6, None)
                h_prime_mu0_batch = torch.Tensor(h_prime_selected).to(device)

                pw1_batch = e_batch * s_batch
                pw0_batch = (1-e_batch) * s_batch + (1-s_batch) * r0_batch

                pred = self.model(x_batch)
                indicator1 = (pw1_batch >= 15).float()
                indicator0 = (pw0_batch >= 15).float()

                # loss0 = -torch.mean(
                #     indicator* ((g_batch*(1-s_batch) / (1-q)) * ((pred * a_batch * (y_batch - mu1_batch)) / pw1_batch)) \
                #     + indicator* ((g_batch*(1-s_batch) / (1-q)) * (((1 - pred) * (1 - a_batch) * (y_batch - mu0_batch)) / pw0_batch)) \
                #     + indicator* (((1-g_batch)*(1-s_batch) / (1-q)) * (((1 - pred) * r0_batch * ((y_batch - h_mu0_batch))) / (h_prime_mu0_batch * pw0_batch))) \
                #     + (((1-g_batch) / (1-q)) * (pred * mu1_batch + (1 - pred) * mu0_batch)))
                # loss0 = -torch.mean(
                #     indicator1 * ((g_batch*(1-s_batch)/(1-q)) * ((pred * a_batch * (y_batch - mu1_batch)) / pw1_batch))
                #     + indicator0 * ((g_batch*(1-s_batch)/(1-q)) * (((1 - pred) * (1 - a_batch) * (y_batch - mu0_batch)) / pw0_batch))
                #     + indicator0 * (((1-g_batch)*(1-s_batch)/(1-q)) * (((1 - pred) * (1 - a_batch) * r0_batch * (y_batch - h_mu0_batch)) / (h_prime_mu0_batch * pw0_batch)))
                #     + (((1-g_batch)/(1-q)) * (pred * mu1_batch + (1 - pred) * mu0_batch)))
                indicator1 = (pw1_batch >= 0.15).float()
                indicator0 = (pw0_batch >= 0.15).float()

                loss0 = -torch.mean(
                    indicator1 * ((g_batch * s_batch / q) * ((pred * a_batch * (y_batch - mu1_batch)) / pw1_batch)) \
                    + indicator0 * ((g_batch * s_batch / q) * (((1.0 - pred) * (1.0 - a_batch) * (y_batch - mu0_batch)) / pw0_batch)) \
                    + indicator0 * (((1.0 - g_batch) * s_batch / q) * (((1.0 - pred) * (1.0 - a_batch) * r0_batch * (y_batch - h_mu0_batch)) / (h_prime_mu0_batch * pw0_batch))) \
                    + ((g_batch / q) * (pred * mu1_batch + (1.0 - pred) * mu0_batch))
                )

                optimizer.zero_grad()
                loss0.backward()
                optimizer.step()

                epoch_loss += loss0.item()

            if epoch_loss > last_loss - tol:
                if early_stop > 10:
                    break
                early_stop += 1

            last_loss = epoch_loss
            # print(epoch, "loss: ", epoch_loss)

    def predict(self, X):
        X = torch.Tensor(X).to(device)
        y = self.model(X).detach().cpu().numpy().reshape(-1,1)
        return y

######## under assumption 1,3-4 ,se estimator, use two datasets to learn the optimal policy of the target dataset
class Model_policy_SW0(nn.Module):
    def __init__(self, input_dim):
        super(Model_policy_SW0, self).__init__()
        self.model = MLP(input_dim)

    def fit(self, x, a, g, y, q,p, s ,e, r0, mu1, mu0, N, num_epoch=1000, batch_size=128, lr=0.01, tol=1e-4, h_mu0_X=None, h_prime_mu0_X=None):
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.model.to(device)

        last_loss = 1e9
        early_stop = 0
        for epoch in range(num_epoch):
            all_idx = np.arange(N)
            total_batch = N // batch_size
            np.random.shuffle(all_idx)
            epoch_loss = 0

            for idx in range(total_batch):
                selected_idx = all_idx[batch_size * idx:(idx + 1) * batch_size]
                x_batch = torch.Tensor(x[selected_idx]).to(device).float()
                a_batch = torch.Tensor(a[selected_idx]).reshape(-1,1).to(device)
                g_batch = torch.Tensor(g[selected_idx]).reshape(-1,1).to(device)
                y_batch = torch.Tensor(y[selected_idx]).reshape(-1,1).to(device)
                mu0_batch = torch.Tensor(mu0[selected_idx]).reshape(-1,1).to(device)
                mu1_batch = torch.Tensor(mu1[selected_idx]).reshape(-1,1).to(device)
                e_batch = torch.Tensor(e[selected_idx]).reshape(-1,1).to(device)
                s_batch = torch.Tensor(s[selected_idx]).reshape(-1,1).to(device)
                r0_batch = torch.Tensor(r0[selected_idx]).reshape(-1,1).to(device)

                pw1_batch = e_batch * s_batch
                pw0_batch = (1-e_batch) * s_batch + (1-s_batch) * r0_batch

                pred = self.model(x_batch)
                indicator = (pw1_batch >= 0.15).float()

                loss0 = -torch.mean(
                    indicator* ((g_batch*(1-s_batch) / (1-q)) * ((pred * a_batch * (y_batch - mu1_batch)) / pw1_batch)) \
                    + indicator* ((g_batch*(1-s_batch) / (1-q)) * (((1 - pred) * (1 - a_batch) * (y_batch - mu0_batch)) / pw0_batch)) \
                    + indicator* (((1-g_batch)*(1-s_batch) / (1-q)) * (((1 - pred) * r0_batch * (y_batch - mu0_batch)) / pw0_batch)) \
                    + (((1-g_batch) / (1-q)) * (pred * mu1_batch + (1 - pred) * mu0_batch)))

                optimizer.zero_grad()
                loss0.backward()
                optimizer.step()

                epoch_loss += loss0.item()

            if epoch_loss > last_loss - tol:
                if early_stop > 10:
                    break
                early_stop += 1

            last_loss = epoch_loss
            # print(epoch, "loss: ", epoch_loss)

    def predict(self, X):
        X = torch.Tensor(X).to(device)
        y = self.model(X).detach().cpu().numpy().reshape(-1,1)
        return y

######## under assumption 1 ,use CATE to learn the optimal policy of the source dataset
class Model_policy_CATE(nn.Module):
    def __init__(self, input_dim):
        super(Model_policy_CATE, self).__init__()
        self.model = MLP(input_dim)

    def fit(self, x, a, g, y, q, p, s ,e, r0, mu1, mu0, N, num_epoch=1000, batch_size=128, lr=0.01, tol=1e-4, h_mu0_X=None, h_prime_mu0_X=None):
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.model.to(device)

        last_loss = 1e9
        early_stop = 0
        for epoch in range(num_epoch):
            all_idx = np.arange(N)
            total_batch = N // batch_size
            np.random.shuffle(all_idx)
            epoch_loss = 0

            for idx in range(total_batch):
                selected_idx = all_idx[batch_size * idx:(idx + 1) * batch_size]
                x_batch = torch.Tensor(x[selected_idx]).to(device).float()
                a_batch = torch.Tensor(a[selected_idx]).reshape(-1,1).to(device)
                g_batch = torch.Tensor(g[selected_idx]).reshape(-1,1).to(device)
                y_batch = torch.Tensor(y[selected_idx]).reshape(-1,1).to(device)
                mu0_batch = torch.Tensor(mu0[selected_idx]).reshape(-1,1).to(device)
                mu1_batch = torch.Tensor(mu1[selected_idx]).reshape(-1,1).to(device)
                e_batch = torch.Tensor(e[selected_idx]).reshape(-1,1).to(device)
                # s_batch = torch.Tensor(s[selected_idx]).reshape(-1,1).to(device)
                # p_batch = torch.Tensor(p[selected_idx]).reshape(-1,1).to(device)

                pred = self.model(x_batch)

                loss1 = -torch.mean(
                    ((g_batch / q) * ((pred * a_batch * (y_batch - mu1_batch)) / e_batch)) \
                    + ((g_batch / q) * (((1 - pred) * (1 - a_batch) * (y_batch - mu0_batch)) / (1 - e_batch))) \
                    + ((g_batch / q) * (pred * mu1_batch + (1 - pred) * mu0_batch)))

                optimizer.zero_grad()
                loss1.backward()
                optimizer.step()

                epoch_loss += loss1.item()

            if epoch_loss > last_loss - tol:
                if early_stop > 10:
                    break
                early_stop += 1

            last_loss = epoch_loss

    def predict(self, X):
        X = torch.Tensor(X).to(device)
        y = self.model(X).detach().cpu().numpy().reshape(-1,1)
        return y
