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

######## under arbitrary assumptions ,OR estimator, use only one dataset to learn the optimal policy of the source dataset
class Model_policy_OR1(nn.Module):
    def __init__(self, input_dim):
        super(Model_policy_OR1, self).__init__()
        self.model = MLP(input_dim)

    def fit(self, x, a, g, y, q,p, s ,e, r0, mu1, mu0,h_mu0_X,h_prime_mu0_X, N, num_epoch=1000, batch_size=128, lr=0.001, tol=1e-4):
                    # (self, x, g, q, mu1, mu0, N, num_epoch=1000, batch_size=64, lr=0.01, tol=1e-4):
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
                # a_batch = torch.Tensor(a[selected_idx]).reshape(-1,1).to(device)
                g_batch = torch.Tensor(g[selected_idx]).reshape(-1,1).to(device)
                # y_batch = torch.Tensor(y[selected_idx]).reshape(-1,1).to(device)
                mu0_batch = torch.Tensor(mu0[selected_idx]).reshape(-1,1).to(device)
                mu1_batch = torch.Tensor(mu1[selected_idx]).reshape(-1,1).to(device)
                # e_batch = torch.Tensor(e[selected_idx]).reshape(-1,1).to(device)
                # s_batch = torch.Tensor(s[selected_idx]).reshape(-1,1).to(device)
                # p_batch = torch.Tensor(p[selected_idx]).reshape(-1,1).to(device)

                pred = self.model(x_batch)

                loss_OR1 = -torch.mean((g_batch / q) * (pred * mu1_batch + (1 - pred) * mu0_batch))

                optimizer.zero_grad()
                loss_OR1.backward()
                optimizer.step()

                epoch_loss += loss_OR1.item()

            if epoch_loss > last_loss - tol:
                if early_stop > 10:
                    break
                early_stop += 1

            last_loss = epoch_loss

    def predict(self, X):
        X = torch.Tensor(X).to(device)
        y = self.model(X).detach().cpu().numpy().reshape(-1,1)
        return y



######## under arbitrary assumptions ,OR estimator, use only one dataset to learn the optimal policy of the target dataset
class Model_policy_OR0(nn.Module):
    def __init__(self, input_dim):
        super(Model_policy_OR0, self).__init__()
        self.model = MLP(input_dim)

    def fit(self, x, a, g, y, q,p, s ,e, r0, mu1, mu0,h_mu0_X,h_prime_mu0_X, N, num_epoch=1000, batch_size=128, lr=0.01, tol=1e-4):
                    # (self, x, g, q, mu1, mu0, N, num_epoch=1000, batch_size=64, lr=0.01, tol=1e-4):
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
                # a_batch = torch.Tensor(a[selected_idx]).reshape(-1,1).to(device)
                g_batch = torch.Tensor(g[selected_idx]).reshape(-1, 1).to(device)
                # y_batch = torch.Tensor(y[selected_idx]).reshape(-1,1).to(device)
                mu0_batch = torch.Tensor(mu0[selected_idx]).reshape(-1, 1).to(device)
                mu1_batch = torch.Tensor(mu1[selected_idx]).reshape(-1, 1).to(device)
                # e_batch = torch.Tensor(e[selected_idx]).reshape(-1,1).to(device)
                # s_batch = torch.Tensor(s[selected_idx]).reshape(-1,1).to(device)
                # p_batch = torch.Tensor(p[selected_idx]).reshape(-1,1).to(device)

                pred = self.model(x_batch)

                loss_OR0 = -torch.mean(((1-g_batch) / (1-q)) * (pred * mu1_batch + (1 - pred) * mu0_batch))

                optimizer.zero_grad()
                loss_OR0.backward()
                optimizer.step()

                epoch_loss += loss_OR0.item()

            if epoch_loss > last_loss - tol:
                if early_stop > 10:
                    break
                early_stop += 1

            last_loss = epoch_loss

    def predict(self, X):
        X = torch.Tensor(X).to(device)
        y = self.model(X).detach().cpu().numpy().reshape(-1,1)
        return y


