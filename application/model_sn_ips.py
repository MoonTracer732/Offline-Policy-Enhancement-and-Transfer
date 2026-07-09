import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class MLP(nn.Module):
    def __init__(self, input_dim):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(64, 32)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.fc3(x)
        x = self.sigmoid(x)
        return x


######## under assumption 1 ,IPW estimator,use only one dataset to learn the optimal policy of the source dataset
class Model_policy_SN_IPS1(nn.Module):
    def __init__(self, input_dim):
        super(Model_policy_SN_IPS1, self).__init__()
        self.model = MLP(input_dim)

    def fit(self, x, a, g, y, q,p, s ,e, r0, mu1, mu0,h_mu0_X,h_prime_mu0_X, N, num_epoch=1000, batch_size=128, lr=0.01, tol=1e-4):
                    # (self, x, a, g, y, q, mu1, mu0,h_mu0_X,h_prime_mu0_X, e, N, num_epoch=1000, batch_size=64, lr=0.01, tol=1e-4):
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.model.to(device)
        # epoch_loss = 0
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

                loss_IPW1 = -torch.mean(
                    ((g_batch / q) * ((pred * a_batch * y_batch) / e_batch)) \
                    + ((g_batch / q) * (((1 - pred) * (1 - a_batch) * y_batch) / (1 - e_batch))) )/torch.mean(g_batch / q)

                optimizer.zero_grad()
                loss_IPW1.backward()
                optimizer.step()

                epoch_loss += loss_IPW1.item()

            if epoch_loss > last_loss - tol:
                if early_stop > 10:
                    break
                early_stop += 1

            last_loss = epoch_loss

    def predict(self, X):
        X = torch.Tensor(X).to(device)
        y = self.model(X).detach().cpu().numpy().reshape(-1,1)
        return y




######## under assumption 1-2 ,IPW estimator, use two datasets to learn the optimal policy of the source dataset
class Model_policy_SN_IPS2(nn.Module):
    def __init__(self, input_dim):
        super(Model_policy_SN_IPS2, self).__init__()
        self.model = MLP(input_dim)

    def fit(self, x, a, g, y, q,p, s ,e, r0, mu1, mu0,h_mu0_X,h_prime_mu0_X, N, num_epoch=1000, batch_size=128, lr=0.01, tol=1e-4):
                    # (self, x, a, g, y, q, mu1, mu0,h_mu0_X,h_prime_mu0_X, e, s, p, N, num_epoch=1000, batch_size=64, lr=0.01, tol=1e-4):
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.model.to(device)
        # epoch_loss = 0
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

                loss_IPW2 = -torch.mean(
                    ((s_batch / q) * ((pred * g_batch * a_batch * y_batch) / p_batch)) \
                    + ((s_batch / q) * (((1 - pred) * (1 - a_batch) * y_batch) / (1 - p_batch))))/torch.mean(s_batch / q)

                optimizer.zero_grad()
                loss_IPW2.backward()
                optimizer.step()

                epoch_loss += loss_IPW2.item()

            if epoch_loss > last_loss - tol:
                if early_stop > 10:
                    break
                early_stop += 1

            last_loss = epoch_loss

    def predict(self, X):
        X = torch.Tensor(X).to(device)
        y = self.model(X).detach().cpu().numpy().reshape(-1,1)
        return y


######## under assumption 1,3, IPW estimator,introducing variance ratio, use two datasets to learn the optimal policy of the source dataset
class Model_policy_SN_IPS3(nn.Module):
    def __init__(self, input_dim):
        super(Model_policy_SN_IPS3, self).__init__()
        self.model = MLP(input_dim)

    def fit(self, x, a, g, y, q,p, s ,e, r0, mu1, mu0,h_mu0_X,h_prime_mu0_X, N, num_epoch=1000, batch_size=128, lr=0.01, tol=1e-4):
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.model.to(device)
        # epoch_loss = 0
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

                loss_IPW3 = -torch.mean(
                    ((g_batch*s_batch / q) * ((pred * a_batch * y_batch) / pw1_batch)) \
                    + ((g_batch*s_batch / q) * (((1 - pred) * (1 - a_batch) * y_batch) / pw0_batch)) \
                    + (((1-g_batch)*s_batch / q) * (((1 - pred) * (1 - a_batch) * y_batch *r0_batch) / pw0_batch)))/torch.mean(g_batch*s_batch / q)

                optimizer.zero_grad()
                loss_IPW3.backward()
                optimizer.step()

                epoch_loss += loss_IPW3.item()

            if epoch_loss > last_loss - tol:
                if early_stop > 10:
                    break
                early_stop += 1

            last_loss = epoch_loss

    def predict(self, X):
        X = torch.Tensor(X).to(device)
        y = self.model(X).detach().cpu().numpy().reshape(-1,1)
        return y
######## under assumption 1,4 ,IPW estimator, use two datasets to learn the optimal policy of the target dataset
class Model_policy_SN_IPS4(nn.Module):
    def __init__(self, input_dim):
        super(Model_policy_SN_IPS4, self).__init__()
        self.model = MLP(input_dim)

    def fit(self, x, a, g, y, q,p, s ,e, r0, mu1, mu0,h_mu0_X,h_prime_mu0_X, N, num_epoch=1000, batch_size=256, lr=0.1, tol=1e-4):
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

                # loss_IPW4 = -torch.mean(
                #     ((g_batch*(1-s_batch) / (1-q)) * ((pred * a_batch * y_batch) / pw1_batch)) \
                #     + ((g_batch*(1-s_batch) / (1-q)) * (((1 - pred) * (1 - a_batch) * y_batch) / pw0_batch)) \
                #     + (((1-g_batch)*(1-s_batch) / (1-q)) * (((1 - pred) * r0_batch * (y_batch - h_mu0_batch)) / (h_prime_mu0_batch * pw0_batch))))/torch.mean(g_batch*(1-s_batch) / (1-q))
                # w1 = (g_batch * (1 - s_batch) / (1 - q)) * (pred * a_batch / pw1_batch)

                # w0_rct = (g_batch * (1 - s_batch) / (1 - q)) * ((1 - pred) * (1 - a_batch) / pw0_batch)

                # w0_ext = ((1 - g_batch) * (1 - s_batch) / (1 - q)) * (
                #     ((1 - pred) * (1 - a_batch) * r0_batch) / pw0_batch
                # )

                # num = (
                #     w1 * y_batch
                #     + w0_rct * y_batch
                #     + w0_ext * ((y_batch - h_mu0_batch) / h_prime_mu0_batch)
                # )

                # den = w1 + w0_rct + w0_ext

                # loss_IPW4 = - torch.sum(num) / (torch.sum(den) + 1e-8)
                loss_IPW4 = -torch.mean(
                    ((g_batch*s_batch / q) * ((pred * a_batch * y_batch) / pw1_batch)) \
                    + ((g_batch*s_batch / q) * (((1 - pred) * (1 - a_batch) * y_batch) / pw0_batch)) \
                    + (((1-g_batch)*s_batch / q) * (((1 - pred) * (1 - a_batch) * r0_batch * (mu0_batch + (y_batch - h_mu0_batch) / h_prime_mu0_batch)) / pw0_batch))
                ) / torch.mean(g_batch*s_batch / q)
                
                optimizer.zero_grad()
                loss_IPW4.backward()
                optimizer.step()

                epoch_loss += loss_IPW4.item()

            if epoch_loss > last_loss - tol:
                if early_stop > 10:
                    break
                early_stop += 1

            last_loss = epoch_loss

    def predict(self, X):
        X = torch.Tensor(X).to(device)
        y = self.model(X).detach().cpu().numpy().reshape(-1,1)
        return y


######## under assumption 1,3-4 ,IPW estimator, use two datasets to learn the optimal policy of the target dataset
class Model_policy_SN_IPS0(nn.Module):
    def __init__(self, input_dim):
        super(Model_policy_SN_IPS0, self).__init__()
        self.model = MLP(input_dim)

    def fit(self, x, a, g, y, q,p, s ,e, r0, mu1, mu0,h_mu0_X,h_prime_mu0_X, N, num_epoch=1000, batch_size=256, lr=0.1, tol=1e-4):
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

                loss_IPW0 = -torch.mean(
                    ((g_batch*(1-s_batch) / (1-q)) * ((pred * a_batch * y_batch) / pw1_batch)) \
                    + ((g_batch*(1-s_batch) / (1-q)) * (((1 - pred) * (1 - a_batch) * y_batch) / pw0_batch)) \
                    + (((1-g_batch)*(1-s_batch) / (1-q)) * (((1 - pred) * r0_batch * y_batch) / pw0_batch)))/torch.mean(g_batch*(1-s_batch) / (1-q))

                optimizer.zero_grad()
                loss_IPW0.backward()
                optimizer.step()

                epoch_loss += loss_IPW0.item()

            if epoch_loss > last_loss - tol:
                if early_stop > 10:
                    break
                early_stop += 1

            last_loss = epoch_loss

    def predict(self, X):
        X = torch.Tensor(X).to(device)
        y = self.model(X).detach().cpu().numpy().reshape(-1,1)
        return y





