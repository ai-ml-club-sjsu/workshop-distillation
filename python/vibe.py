# kd_mnist.py
# Minimal, runnable knowledge-distillation example on MNIST (PyTorch)
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------
# 1) Models (Teacher > Student)
# -------------------------
class TeacherNet(nn.Module):
	# ~1.1M params (bigger than student)
	def __init__(self):
		super().__init__()
		self.features = nn.Sequential(
			nn.Conv2d(1, 64, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(64),
			nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
			nn.MaxPool2d(2),							   # 14x14
			nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(128),
			nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
			nn.MaxPool2d(2),							   # 7x7
		)
		self.head = nn.Sequential(
			nn.Flatten(),
			nn.Linear(128*7*7, 512), nn.ReLU(), nn.Dropout(0.3),
			nn.Linear(512, 10)
		)
	def forward(self, x): return self.head(self.features(x))

class StudentNet(nn.Module):
	# ~90k params (smaller)
	def __init__(self):
		super().__init__()
		self.features = nn.Sequential(
			nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
			nn.MaxPool2d(2),				 # 14x14
			nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
			nn.MaxPool2d(2),				 # 7x7
		)
		self.head = nn.Sequential(
			nn.Flatten(),
			nn.Linear(32*7*7, 64), nn.ReLU(),
			nn.Linear(64, 10)
		)
	def forward(self, x): return self.head(self.features(x))

# -------------------------
# 2) Data
# -------------------------
def loaders(bs=128):
	tfm = transforms.Compose([transforms.ToTensor()])
	train = datasets.MNIST(root="./data", train=True, download=True, transform=tfm)
	test  = datasets.MNIST(root="./data", train=False, download=True, transform=tfm)
	return (
		DataLoader(train, batch_size=bs, shuffle=True, num_workers=2, pin_memory=True),
		DataLoader(test,  batch_size=bs, shuffle=False, num_workers=2, pin_memory=True),
	)

# -------------------------
# 3) Training helpers
# -------------------------
@torch.no_grad()
def evaluate(net, loader):
	net.eval()
	correct = 0; total = 0; loss_accum = 0.0
	ce = nn.CrossEntropyLoss()
	for x,y in loader:
		x,y = x.to(DEVICE), y.to(DEVICE)
		logits = net(x)
		loss_accum += ce(logits, y).item() * y.size(0)
		pred = logits.argmax(1)
		correct += (pred == y).sum().item()
		total += y.size(0)
	return loss_accum/total, correct/total

def train_teacher(epochs=2, lr=1e-3):
	tr_loader, te_loader = loaders()
	net = TeacherNet().to(DEVICE)
	opt = torch.optim.Adam(net.parameters(), lr=lr)
	ce = nn.CrossEntropyLoss()

	for ep in range(1, epochs+1):
		print(f"[Teacher] epoch {ep}: ",end="")
		net.train()
		for x,y in tr_loader:
			x,y = x.to(DEVICE), y.to(DEVICE)
			opt.zero_grad()
			loss = ce(net(x), y)
			loss.backward(); opt.step()
		tl, ta = evaluate(net, te_loader)
		print(f"test_loss={tl:.4f}, acc={ta*100:.2f}%")
	return net

def kd_loss(student_logits, teacher_logits, y, T=4.0, alpha=0.5):
	"""
	Standard KD loss:
	  alpha * CE(student, y) +
	  (1 - alpha) * T^2 * KL(softmax(student/T) || softmax(teacher/T))
	"""
	# Hard labels term
	ce = F.cross_entropy(student_logits, y)

	# Soft targets term (teacher/student both softened by T)
	p_s = F.log_softmax(student_logits / T, dim=1)
	p_t = F.softmax(teacher_logits / T, dim=1)
	kl = F.kl_div(p_s, p_t, reduction="batchmean")  # KL(student || teacher)

	return alpha * ce + (1 - alpha) * (T * T) * kl

def train_student_with_kd(teacher, epochs=4, lr=1e-3, T=4.0, alpha=0.5):
	tr_loader, te_loader = loaders()
	student = StudentNet().to(DEVICE)
	opt = torch.optim.Adam(student.parameters(), lr=lr)

	teacher.eval()  # fixed teacher
	for ep in range(1, epochs+1):
		student.train()
		for x,y in tr_loader:
			x,y = x.to(DEVICE), y.to(DEVICE)
			with torch.no_grad():
				t_logits = teacher(x)
			s_logits = student(x)
			loss = kd_loss(s_logits, t_logits, y, T=T, alpha=alpha)
			opt.zero_grad(); loss.backward(); opt.step()
		tl, ta = evaluate(student, te_loader)
		print(f"[Student-KD] epoch {ep}: test_loss={tl:.4f}, acc={ta*100:.2f}%")
	return student

def train_student_from_scratch(epochs=4, lr=1e-3):
	tr_loader, te_loader = loaders()
	net = StudentNet().to(DEVICE)
	opt = torch.optim.Adam(net.parameters(), lr=lr)
	ce = nn.CrossEntropyLoss()
	for ep in range(1, epochs+1):
		net.train()
		for x,y in tr_loader:
			x,y = x.to(DEVICE), y.to(DEVICE)
			opt.zero_grad()
			loss = ce(net(x), y)
			loss.backward(); opt.step()
		tl, ta = evaluate(net, te_loader)
		print(f"[Student-CE] epoch {ep}: test_loss={tl:.4f}, acc={ta*100:.2f}%")
	return net

# -------------------------
# 4) Run
# -------------------------
if __name__ == "__main__":
	torch.manual_seed(0)
	teacher = train_teacher(epochs=2, lr=1e-3)		  # quick train for demo
	print("\n-- Distilling (KD) --")
	student_kd = train_student_with_kd(teacher, epochs=4, lr=1e-3, T=4.0, alpha=0.5)

	print("\n-- Student from scratch (baseline) --")
	student_ce = train_student_from_scratch(epochs=4, lr=1e-3)
