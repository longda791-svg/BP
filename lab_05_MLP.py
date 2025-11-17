import os
import numpy as np
import matplotlib.pyplot as plt

# Sigmoid 激活函数及其导数
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# ReLU 激活函数及其导数
def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return np.where(x > 0, 1, 0)

# 数据生成
def generate_data():
    np.random.seed(42)
    # 类别1：一、三象限
    x1 = np.random.uniform(-1, 0, (100, 2))
    y1 = np.zeros(100)
    
    # 类别2：二、四象限
    x2 = np.random.uniform(0, 1, (100, 2))
    y2 = np.ones(100)
    
    X = np.vstack([x1, x2])
    Y = np.hstack([y1, y2])
    
    return X, Y

# 添加 Tanh 和 Leaky ReLU 激活函数
def tanh(x):
    return np.tanh(x)

def tanh_derivative(x):
    return 1 - np.tanh(x) ** 2

def leaky_relu(x, alpha=0.01):
    return np.where(x > 0, x, alpha * x)

def leaky_relu_derivative(x, alpha=0.01):
    return np.where(x > 0, 1, alpha)

# 修改 MLP 类以支持更多激活函数
class MLP:
    def __init__(self, input_size, hidden_size, output_size, activation_function='sigmoid'):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.activation_function = activation_function
        
        # 权重初始化
        self.w1 = np.random.randn(self.input_size, self.hidden_size)
        self.b1 = np.zeros((1, self.hidden_size))
        self.w2 = np.random.randn(self.hidden_size, self.output_size)
        self.b2 = np.zeros((1, self.output_size))

        # 选择激活函数
        if activation_function == 'sigmoid':
            self.activation = sigmoid
            self.activation_derivative = sigmoid_derivative
        elif activation_function == 'relu':
            self.activation = relu
            self.activation_derivative = relu_derivative
        elif activation_function == 'tanh':
            self.activation = tanh
            self.activation_derivative = tanh_derivative
        elif activation_function == 'leaky_relu':
            self.activation = leaky_relu
            self.activation_derivative = leaky_relu_derivative

    # 正向传播
    def forward(self, X):
        self.z1 = np.dot(X, self.w1) + self.b1
        self.a1 = self.activation(self.z1)
        self.z2 = np.dot(self.a1, self.w2) + self.b2
        self.a2 = self.activation(self.z2)
        return self.a2
    
    # 反向传播
    def backward(self, X, y, learning_rate):
        m = X.shape[0]
        error = self.a2 - y.reshape(-1, 1)
        
        d_a2 = error * self.activation_derivative(self.a2)
        d_w2 = np.dot(self.a1.T, d_a2) / m
        d_b2 = np.sum(d_a2, axis=0, keepdims=True) / m
        
        d_a1 = np.dot(d_a2, self.w2.T) * self.activation_derivative(self.a1)
        d_w1 = np.dot(X.T, d_a1) / m
        d_b1 = np.sum(d_a1, axis=0, keepdims=True) / m
        
        # 更新权重
        self.w1 -= learning_rate * d_w1
        self.b1 -= learning_rate * d_b1
        self.w2 -= learning_rate * d_w2
        self.b2 -= learning_rate * d_b2

    # 训练模型
    def train(self, X, y, epochs, learning_rate):
        loss_history = []
        for epoch in range(epochs):
            self.forward(X)
            self.backward(X, y, learning_rate)
            
            # 计算损失
            loss = np.mean((self.a2 - y.reshape(-1, 1)) ** 2)
            loss_history.append(loss)
            if epoch % 100 == 0:
                print(f"Epoch {epoch}/{epochs}, Loss: {loss:.4f}")
        return loss_history

# 可视化训练结果
def plot_results(X, y, model, loss_history):
    plt.figure(figsize=(12, 6))
    
    # 绘制分类结果
    plt.subplot(1, 2, 1)
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                         np.linspace(y_min, y_max, 100))
    Z = model.forward(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    plt.contourf(xx, yy, Z, levels=np.linspace(0, 1, 11), cmap='coolwarm', alpha=0.6)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', edgecolors='k')
    plt.title('Classification Result')

    # 绘制损失曲线
    plt.subplot(1, 2, 2)
    plt.plot(loss_history)
    plt.title('Loss Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    
    plt.tight_layout()
    # 返回当前 figure 对象，调用方可选择保存到文件或显示
    return plt.gcf()

# 实验主程序
if __name__ == '__main__':
    # 数据生成
    X, Y = generate_data()

    # 模型创建
    model_sigmoid = MLP(input_size=2, hidden_size=5, output_size=1, activation_function='sigmoid')
    model_relu = MLP(input_size=2, hidden_size=5, output_size=1, activation_function='relu')

    # 训练模型
    loss_history_sigmoid = model_sigmoid.train(X, Y, epochs=1000, learning_rate=0.01)
    loss_history_relu = model_relu.train(X, Y, epochs=1000, learning_rate=0.01)

    # 可视化结果
    # 创建 images 目录
    images_dir = os.path.join(os.path.dirname(__file__), 'images')
    os.makedirs(images_dir, exist_ok=True)

    fig1 = plot_results(X, Y, model_sigmoid, loss_history_sigmoid)
    sigmoid_path = os.path.join(images_dir, 'sigmoid_result.png')
    fig1.savefig(sigmoid_path, dpi=150)
    plt.close(fig1)

    fig2 = plot_results(X, Y, model_relu, loss_history_relu)
    relu_path = os.path.join(images_dir, 'relu_result.png')
    fig2.savefig(relu_path, dpi=150)
    plt.close(fig2)

    print(f"Saved figures:\n - {sigmoid_path}\n - {relu_path}")
