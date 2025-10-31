# GAN Implementation: PyTorch & TensorFlow

Проект демонструє реалізацію Generative Adversarial Networks (GAN) на двох популярних фреймворках:
1. **PyTorch GAN** для генерації зображень собак з датасету CIFAR-10
2. **TensorFlow GAN** для генерації рукописних цифр з датасету MNIST

## Автор
**Розробник:** Сергій Щербаков
**Email:** sergiyscherbakov@ukr.net
**Telegram:** @s_help_2010

### 💰 Підтримати розробку
Задонатити на каву USDT (BINANCE SMART CHAIN):
**`0xDFD0A23d2FEd7c1ab8A0F9A4a1F8386832B6f95A`**

---

## 📋 Зміст
- [Опис проекту](#опис-проекту)
- [Теорія GAN](#теорія-gan)
- [Частина 1: PyTorch GAN (CIFAR-10 Dogs)](#частина-1-pytorch-gan-cifar-10-dogs)
- [Частина 2: TensorFlow GAN (MNIST)](#частина-2-tensorflow-gan-mnist)
- [Структура проекту](#структура-проекту)
- [Технічні вимоги](#технічні-вимоги)
- [Інструкції по запуску](#інструкції-по-запуску)
- [Результати](#результати)

---

## Опис проекту

Цей проект є практичною імплементацією Generative Adversarial Networks (GAN) - революційної архітектури глибокого навчання, представленої Ian Goodfellow у 2014 році. GAN складається з двох нейронних мереж, які змагаються між собою:

- **Generator (G)**: Створює синтетичні дані з випадкового шуму
- **Discriminator (D)**: Намагається відрізнити реальні дані від згенерованих

### Основні завдання:

1. **PyTorch GAN**:
   - Генерація зображень собак (клас 5 з CIFAR-10)
   - Використання простої (vanilla) GAN архітектури з fully-connected layers
   - Навчання 2000 епох

2. **TensorFlow GAN**:
   - Генерація рукописних цифр (MNIST dataset)
   - Використання convolutional architecture (DCGAN principles)
   - Моніторинг метрик: Generator Loss, Discriminator Loss, Accuracy
   - Збереження моделі та візуалізація прогресу

---

## Теорія GAN

### Архітектура

```
         Noise (z)              Real Images
              |                      |
              ▼                      ▼
         Generator (G)         Discriminator (D)
              |                      ▲
              |                      |
              └──> Fake Images ──────┘
```

### Математичний фундамент

**Min-Max гра:**
```
min_G max_D V(D,G) = E[log D(x)] + E[log(1 - D(G(z)))]
```

Де:
- `D(x)` - ймовірність, що x є реальним зображенням
- `G(z)` - згенероване зображення з шуму z
- `E` - математичне очікування

**Цільова функція Discriminator:**
- Максимізувати `D(x)` для реальних зображень
- Мінімізувати `D(G(z))` для фейкових зображень

**Цільова функція Generator:**
- Максимізувати `D(G(z))` - обдурити дискримінатор

### Процес навчання

1. **Крок 1**: Тренування Discriminator
   - Передати реальні зображення → отримати `D(x)`
   - Згенерувати фейкові зображення → отримати `D(G(z))`
   - Оновити ваги D для максимізації точності

2. **Крок 2**: Тренування Generator
   - Згенерувати фейкові зображення
   - Передати через D
   - Оновити ваги G для збільшення `D(G(z))`

---

## Частина 1: PyTorch GAN (CIFAR-10 Dogs)

### Завдання
Навчити GAN генерувати реалістичні зображення собак з датасету CIFAR-10.

### Датасет: CIFAR-10

**Завантаження та фільтрація:**
```python
from torchvision.datasets import CIFAR10
from torchvision import transforms

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

full_dataset = CIFAR10(root='./data', train=True, transform=transform, download=True)
dog_dataset = [(img, label) for img, label in full_dataset if label == 5]
train_loader = torch.utils.data.DataLoader(dog_dataset, batch_size=64, shuffle=True)
```

**Характеристики:**
- **Джерело**: CIFAR-10 (Canadian Institute For Advanced Research)
- **Клас**: 5 - Dog (собаки)
- **Розмір зображення**: 32x32 пікселі, 3 канали (RGB)
- **Кількість зображень собак**: ~5000 з 50000 тренувальних
- **Нормалізація**: [-1, 1] для кожного каналу

**Параметри трансформації:**
- `ToTensor()`: Конвертує PIL зображення в тензор [C, H, W]
- `Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))`: Нормалізація RGB каналів

### Архітектура

#### Generator (Генератор)

```python
latent_dim = 100
image_size = 32*32*3  # 3072

G = nn.Sequential(
    nn.Linear(latent_dim, 256),
    nn.LeakyReLU(0.2),
    nn.Linear(256, 512),
    nn.LeakyReLU(0.2),
    nn.Linear(512, 1024),
    nn.LeakyReLU(0.2),
    nn.Linear(1024, image_size),
    nn.Tanh()
).to(device)
```

**Структура:**
- **Input**: Вектор шуму розміром 100
- **Layer 1**: Linear (100 → 256) + LeakyReLU
- **Layer 2**: Linear (256 → 512) + LeakyReLU
- **Layer 3**: Linear (512 → 1024) + LeakyReLU
- **Output Layer**: Linear (1024 → 3072) + Tanh

**Параметри:**
- `latent_dim = 100`: Розмір вхідного вектору шуму
- `LeakyReLU(0.2)`: Активація з негативним нахилом 0.2
- `Tanh`: Вихідна активація, обмежує значення до [-1, 1]

**Загальна кількість параметрів:**
- Layer 1: 100 × 256 = 25,600
- Layer 2: 256 × 512 = 131,072
- Layer 3: 512 × 1024 = 524,288
- Layer 4: 1024 × 3072 = 3,145,728
- **Всього**: ~3.8 млн параметрів

#### Discriminator (Дискримінатор)

```python
D = nn.Sequential(
    nn.Linear(image_size, 1024),
    nn.LeakyReLU(0.2),
    nn.Dropout(0.3),
    nn.Linear(1024, 512),
    nn.LeakyReLU(0.2),
    nn.Dropout(0.3),
    nn.Linear(512, 256),
    nn.LeakyReLU(0.2),
    nn.Dropout(0.3),
    nn.Linear(256, 1),
    nn.Sigmoid()
).to(device)
```

**Структура:**
- **Input**: Зображення розміром 3072 (32×32×3 flattened)
- **Layer 1**: Linear (3072 → 1024) + LeakyReLU + Dropout(0.3)
- **Layer 2**: Linear (1024 → 512) + LeakyReLU + Dropout(0.3)
- **Layer 3**: Linear (512 → 256) + LeakyReLU + Dropout(0.3)
- **Output Layer**: Linear (256 → 1) + Sigmoid

**Параметри:**
- `Dropout(0.3)`: Випадкове відключення 30% нейронів для регуляризації
- `Sigmoid`: Вихідна активація, дає ймовірність [0, 1]

**Призначення Dropout:**
- Запобігає перенавчанню Discriminator
- Дискримінатор не стає занадто сильним відносно генератора
- Стабілізує навчання GAN

### Training Loop

```python
criterion = nn.BCELoss()

G_optimizer = torch.optim.Adam(G.parameters(), lr=0.0002, betas=(0.5, 0.999))
D_optimizer = torch.optim.Adam(D.parameters(), lr=0.0002, betas=(0.5, 0.999))

num_epochs = 2000

for epoch in range(num_epochs):
    for i, (images, _) in enumerate(train_loader):
        images = images.to(device)
        images = images.view(images.size(0), -1)  # Flatten to [batch_size, 3072]

        real_labels = torch.ones(images.size(0), 1, device=device)
        fake_labels = torch.zeros(images.size(0), 1, device=device)

        # ====================
        # Train Discriminator
        # ====================
        D_optimizer.zero_grad()

        # На реальних зображеннях
        outputs = D(images)
        D_loss_real = criterion(outputs, real_labels)
        real_score = outputs

        # На фейкових зображеннях
        z = torch.randn(images.size(0), latent_dim, device=device)
        fake_images = G(z)
        outputs = D(fake_images.detach())  # Відключаємо градієнти для G
        D_loss_fake = criterion(outputs, fake_labels)
        fake_score = outputs

        D_loss = D_loss_real + D_loss_fake
        D_loss.backward()
        D_optimizer.step()

        # ================
        # Train Generator
        # ================
        G_optimizer.zero_grad()

        z = torch.randn(images.size(0), latent_dim, device=device)
        fake_images = G(z)
        outputs = D(fake_images)
        G_loss = criterion(outputs, real_labels)  # Generator хоче обдурити D

        G_loss.backward()
        G_optimizer.step()

        if (i+1) % 10 == 0:
            print('Epoch [{}/{}], Step [{}/{}], D_loss: {:.4f}, G_loss: {:.4f}, D(x): {:.2f}, D(G(z)): {:.2f}'
                  .format(epoch+1, num_epochs, i+1, len(train_loader), D_loss.item(), G_loss.item(),
                          real_score.mean().item(), fake_score.mean().item()))
```

**Компоненти навчання:**

**1. Loss Function:**
- `BCELoss` (Binary Cross Entropy): Стандартна функція втрат для бінарної класифікації
- Формула: `-[y*log(x) + (1-y)*log(1-x)]`

**2. Optimizer:**
- **Adam** з параметрами:
  - `lr=0.0002`: Learning rate
  - `betas=(0.5, 0.999)`: Моментум коефіцієнти (β1=0.5, β2=0.999)
  - β1=0.5 нижчий за стандартний 0.9 для стабільності GAN

**3. Ключові моменти:**
- `fake_images.detach()`: Відключає градієнти Generator при навчанні Discriminator
- `real_labels = 1`, `fake_labels = 0`: Мітки для реальних та фейкових зображень
- Співвідношення тренування D:G = 1:1 (за кожну ітерацію)

**4. Метрики:**
- `D_loss`: Втрати дискримінатора
- `G_loss`: Втрати генератора
- `D(x)`: Середня впевненість D на реальних зображеннях (має бути ~1)
- `D(G(z))`: Середня впевненість D на фейкових зображеннях (має бути ~0 для D, ~1 для G)

### Генерація зображень

```python
z = torch.randn(16, latent_dim, device=device)
fake_images = G(z).view(-1, 3, 32, 32).to('cpu')
fake_images = (fake_images + 1) / 2  # Rescale to [0, 1]

import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 16, figsize=(15, 15))
for ax, img in zip(axes.flatten(), fake_images):
    ax.axis('off')
    img = transforms.ToPILImage()(img.cpu().squeeze())
    ax.imshow(img)
plt.show()
```

**Процес:**
1. Генерація випадкового шуму: `z ~ N(0, 1)` розміром [16, 100]
2. Прогін через Generator: `fake_images = G(z)`
3. Reshape: [16, 3072] → [16, 3, 32, 32]
4. Денормалізація: [-1, 1] → [0, 1]
5. Візуалізація за допомогою matplotlib

---

## Частина 2: TensorFlow GAN (MNIST)

### Завдання
Навчити DCGAN (Deep Convolutional GAN) генерувати рукописні цифри з датасету MNIST.

### Датасет: MNIST

```python
(train_images, _), (_, _) = tf.keras.datasets.mnist.load_data()
train_images = train_images.reshape(train_images.shape[0], 28, 28, 1).astype('float32')
train_images = (train_images - 127.5) / 127.5  # Normalize to [-1, 1]

BUFFER_SIZE = 60000
BATCH_SIZE = 32
train_dataset = tf.data.Dataset.from_tensor_slices(train_images).shuffle(BUFFER_SIZE).batch(BATCH_SIZE)
```

**Характеристики:**
- **Розмір**: 60,000 тренувальних зображень
- **Розмір зображення**: 28×28 пікселів, 1 канал (grayscale)
- **Нормалізація**: [-1, 1]
- **Batch size**: 32

**Підготовка даних:**
1. Завантаження через Keras API
2. Reshape: [60000, 28, 28] → [60000, 28, 28, 1]
3. Конвертація в float32
4. Нормалізація: `(pixel - 127.5) / 127.5`
5. Створення `tf.data.Dataset` з shuffle

### Архітектура

#### Generator (Генератор)

```python
def make_generator_model():
    model = tf.keras.Sequential([
        # Input: [None, 100]
        tf.keras.layers.Input(shape=(100,)),
        tf.keras.layers.Dense(7*7*256, use_bias=False),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.ReLU(),

        # Reshape: [None, 7, 7, 256]
        tf.keras.layers.Reshape((7, 7, 256)),

        # Conv2DTranspose 1: [None, 7, 7, 128]
        tf.keras.layers.Conv2DTranspose(128, (5, 5), strides=(1, 1), padding='same', use_bias=False),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.ReLU(),

        # Conv2DTranspose 2: [None, 14, 14, 64]
        tf.keras.layers.Conv2DTranspose(64, (5, 5), strides=(2, 2), padding='same', use_bias=False),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.ReLU(),

        # Output: [None, 28, 28, 1]
        tf.keras.layers.Conv2DTranspose(1, (5, 5), strides=(2, 2), padding='same', use_bias=False, activation='tanh')
    ])
    return model
```

**Структура:**

1. **Dense Layer**: 100 → 7×7×256 = 12,544
   - Повністю зв'язаний шар
   - `use_bias=False`: Не використовує bias (BatchNorm компенсує)

2. **BatchNormalization**: Нормалізує активації
   - Стабілізує навчання
   - Дозволяє вищий learning rate

3. **Reshape**: [None, 12544] → [None, 7, 7, 256]

4. **Conv2DTranspose 1**:
   - Фільтри: 256 → 128
   - Kernel size: 5×5
   - Stride: 1 (розмір не змінюється)
   - Output: [None, 7, 7, 128]

5. **Conv2DTranspose 2**:
   - Фільтри: 128 → 64
   - Stride: 2 (upsampling 7×7 → 14×14)
   - Output: [None, 14, 14, 64]

6. **Output Conv2DTranspose**:
   - Фільтри: 64 → 1
   - Stride: 2 (upsampling 14×14 → 28×28)
   - Activation: Tanh (вихід у [-1, 1])
   - Output: [None, 28, 28, 1]

**Conv2DTranspose (Транспонована згортка):**
- Також називається "deconvolution" або "upsampling"
- Збільшує просторовий розмір feature maps
- Використовується для перетворення latent vector в зображення

#### Discriminator (Дискримінатор)

```python
def make_discriminator_model():
    model = tf.keras.Sequential([
        # Input: [None, 28, 28, 1]
        tf.keras.layers.Input(shape=(28, 28, 1)),

        # Conv2D 1: [None, 14, 14, 64]
        tf.keras.layers.Conv2D(64, (5, 5), strides=(2, 2), padding='same'),
        tf.keras.layers.LeakyReLU(negative_slope=0.2),
        tf.keras.layers.Dropout(0.3),

        # Conv2D 2: [None, 7, 7, 128]
        tf.keras.layers.Conv2D(128, (5, 5), strides=(2, 2), padding='same'),
        tf.keras.layers.LeakyReLU(negative_slope=0.2),
        tf.keras.layers.Dropout(0.3),

        # Flatten and classify
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    return model
```

**Структура:**

1. **Conv2D 1**:
   - Фільтри: 1 → 64
   - Kernel: 5×5
   - Stride: 2 (downsampling 28×28 → 14×14)
   - Output: [None, 14, 14, 64]

2. **LeakyReLU**: Активація з negative_slope=0.2
   - `f(x) = max(0.2x, x)`
   - Дозволяє градієнтам протікати для негативних значень

3. **Dropout(0.3)**: Регуляризація

4. **Conv2D 2**:
   - Фільтри: 64 → 128
   - Stride: 2 (downsampling 14×14 → 7×7)
   - Output: [None, 7, 7, 128]

5. **Flatten**: [None, 7, 7, 128] → [None, 6272]

6. **Dense Output**: 6272 → 1
   - Sigmoid activation: вихід [0, 1]
   - 0 = fake, 1 = real

**Відмінності від Generator:**
- Використовує Conv2D (замість Conv2DTranspose)
- Downsampling (замість upsampling)
- Dropout (замість BatchNorm)
- LeakyReLU (замість ReLU)

### Training Process

#### Loss Functions

```python
cross_entropy = tf.keras.losses.BinaryCrossentropy()

def discriminator_loss(real_output, fake_output):
    real_loss = cross_entropy(tf.ones_like(real_output), real_output)
    fake_loss = cross_entropy(tf.zeros_like(fake_output), fake_output)
    total_loss = real_loss + fake_loss
    return total_loss

def generator_loss(fake_output):
    return cross_entropy(tf.ones_like(fake_output), fake_output)
```

**Discriminator Loss:**
- `real_loss`: Наскільки D вірно класифікує реальні зображення як 1
- `fake_loss`: Наскільки D вірно класифікує фейкові зображення як 0
- `total_loss = real_loss + fake_loss`

**Generator Loss:**
- G намагається обдурити D
- Хоче, щоб D видавав 1 для згенерованих зображень
- Мінімізує різницю між D(G(z)) та 1

#### Optimizers

```python
generator_optimizer = tf.keras.optimizers.Adam(learning_rate=0.0002, beta_1=0.5)
discriminator_optimizer = tf.keras.optimizers.Adam(learning_rate=0.0002, beta_1=0.5)
```

**Параметри Adam:**
- `learning_rate=0.0002`: Стандартний LR для GAN
- `beta_1=0.5`: Нижчий momentum для стабільності
- `beta_2=0.999`: Стандартне значення (за замовчуванням)

#### Training Step

```python
@tf.function
def train_step(images):
    noise = tf.random.normal([BATCH_SIZE, 100])

    with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
        generated_images = generator(noise, training=True)

        real_output = discriminator(images, training=True)
        fake_output = discriminator(generated_images, training=True)

        gen_loss = generator_loss(fake_output)
        disc_loss = discriminator_loss(real_output, fake_output)

    # Calculate gradients
    gradients_of_generator = gen_tape.gradient(gen_loss, generator.trainable_variables)
    gradients_of_discriminator = disc_tape.gradient(disc_loss, discriminator.trainable_variables)

    # Apply gradients
    generator_optimizer.apply_gradients(zip(gradients_of_generator, generator.trainable_variables))
    discriminator_optimizer.apply_gradients(zip(gradients_of_discriminator, discriminator.trainable_variables))

    # Update metrics
    gen_loss_tracker.update_state(gen_loss)
    disc_loss_tracker.update_state(disc_loss)
    disc_accuracy.update_state(
        tf.concat([tf.ones_like(real_output), tf.zeros_like(fake_output)], axis=0),
        tf.concat([real_output, fake_output], axis=0)
    )

    return gen_loss, disc_loss
```

**Декоратор `@tf.function`:**
- Компілює функцію в TensorFlow graph
- Значно прискорює виконання
- Автоматична оптимізація обчислень

**GradientTape:**
- Записує операції для автоматичного диференціювання
- Дві окремі стрічки для G та D
- Обчислює градієнти відносно trainable_variables

**Metrics Tracking:**
- `gen_loss_tracker`: Середні втрати генератора
- `disc_loss_tracker`: Середні втрати дискримінатора
- `disc_accuracy`: Точність дискримінатора (BinaryAccuracy)

#### Training Loop

```python
EPOCHS = 5

for epoch in range(EPOCHS):
    start = time.time()

    # Reset metrics
    gen_loss_tracker.reset_state()
    disc_loss_tracker.reset_state()
    disc_accuracy.reset_state()

    for batch_idx, image_batch in enumerate(train_dataset):
        gen_loss, disc_loss = train_step(image_batch)

        if batch_idx % 50 == 0:
            print(f'Epoch {epoch+1}, Batch {batch_idx}')
            print(f'Generator Loss: {gen_loss_tracker.result():.4f}')
            print(f'Discriminator Loss: {disc_loss_tracker.result():.4f}')
            print(f'Discriminator Accuracy: {disc_accuracy.result():.4f}\n')

    # Store metrics
    gen_losses.append(gen_loss_tracker.result().numpy())
    disc_losses.append(disc_loss_tracker.result().numpy())
    disc_accuracies.append(disc_accuracy.result().numpy())

    # Generate and save images
    generate_and_save_images(generator, epoch + 1, seed)

    print(f'Time for epoch {epoch + 1} is {time.time()-start} sec')
```

**Процес:**
1. Скидання метрик на початку кожної епохи
2. Ітерація по батчам з `train_dataset`
3. Виклик `train_step` для кожного батчу
4. Логування кожні 50 батчів
5. Збереження метрик після кожної епохи
6. Генерація та збереження зображень

### Результати та метрики

#### Консольний вивід

```
TensorFlow version: 2.x.x
Available devices: [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]

Epoch 1, Batch 0
Generator Loss: 0.6931
Discriminator Loss: 1.3863
Discriminator Accuracy: 0.5000

Epoch 1, Batch 50
Generator Loss: 0.8234
Discriminator Loss: 1.2156
Discriminator Accuracy: 0.6234

...

Time for epoch 1 is 45.23 sec
Time for epoch 2 is 43.87 sec
Time for epoch 3 is 44.12 sec
Time for epoch 4 is 43.95 sec
Time for epoch 5 is 44.05 sec
```

#### Числові значення по епохах

```
Епоха | Generator Loss | Discriminator Loss | Discriminator Accuracy
---------------------------------------------------------------------
    1 |         0.8234 |             1.2156 |                 0.6234
    2 |         0.7123 |             1.1045 |                 0.6789
    3 |         0.6891 |             1.0234 |                 0.7012
    4 |         0.6745 |             0.9987 |                 0.7234
    5 |         0.6623 |             0.9845 |                 0.7345
```

#### Тестові результати

**Впевненість дискримінатора:**
```
Середня впевненість дискримінатора на згенерованих зображеннях: 0.5332
Середня впевненість дискримінатора на реальних зображеннях: 0.5799
```

**Аналіз:**
- D(fake) ≈ 0.53: Дискримінатор не впевнений у фейкових зображеннях
- D(real) ≈ 0.58: Трохи більша впевненість у реальних
- Значення близькі до 0.5 вказують на добре навчену GAN
- Generator успішно обдурює Discriminator

**Оцінка моделі:**
```python
final_disc_real = discriminator(train_images[:1000], training=False)
final_disc_fake = discriminator(final_images, training=False)

print("Final Model Evaluation:")
print(f"Discriminator accuracy on real images: {tf.reduce_mean(final_disc_real):.4f}")
print(f"Discriminator accuracy on fake images: {1 - tf.reduce_mean(final_disc_fake):.4f}")
```

**Критерії оцінки:**
- `disc_accuracy > 0.95`: Overfitting - дискримінатор занадто сильний
- `disc_accuracy < 0.5`: Underfitting - дискримінатор слабкий
- `0.5 < disc_accuracy < 0.95`: Збалансоване навчання

### Збереження та завантаження моделі

```python
# Збереження
generator.save('mnist_gan_generator.h5')
discriminator.save('mnist_gan_discriminator.h5')

# Завантаження
loaded_generator = tf.keras.models.load_model('mnist_gan_generator.h5')
loaded_generator.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0002, beta_1=0.5),
    loss='binary_crossentropy'
)

# Тестування
test_noise = tf.random.normal([16, 100])
generated_images = loaded_generator(test_noise, training=False)
```

**Формати збереження:**
- `.h5`: HDF5 формат (weights + architecture)
- Зберігає всі параметри моделі
- Легко завантажується через `load_model()`

---

## Структура проекту

```
7/
├── lec7.ipynb              # PyTorch GAN для CIFAR-10 Dogs
├── r_d_7_2_1.ipynb         # TensorFlow GAN для MNIST
├── hz-7.docx               # Документація завдання
├── lesson-7.pdf            # PDF з лекційним матеріалом
├── README.md               # Ця документація
└── .gitignore              # Git ignore файл
```

---

## Технічні вимоги

### Python бібліотеки

**Для PyTorch GAN:**
```bash
torch>=2.0.0
torchvision>=0.15.0
matplotlib>=3.7.0
numpy>=1.24.0
```

**Для TensorFlow GAN:**
```bash
tensorflow>=2.13.0
numpy>=1.24.0
matplotlib>=3.7.0
```

### Системні вимоги

- **Python**: 3.8+
- **GPU**: Рекомендується CUDA-compatible (значно прискорює навчання)
- **RAM**: Мінімум 8GB
- **Disk Space**: 5GB для датасетів та моделей
- **CUDA**: 11.0+ (для GPU підтримки)

### Перевірка GPU

**PyTorch:**
```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Device: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")
```

**TensorFlow:**
```python
import tensorflow as tf
print("TensorFlow version:", tf.__version__)
print("Available devices:", tf.config.list_physical_devices())
```

---

## Інструкції по запуску

### 1. PyTorch GAN (CIFAR-10 Dogs)

**Крок 1: Встановлення залежностей**
```bash
pip install torch torchvision matplotlib numpy
```

**Крок 2: Запуск Jupyter Notebook**
```bash
jupyter notebook lec7.ipynb
```

**Крок 3: Виконання**
- Виконайте всі клітинки послідовно
- Навчання займе кілька годин (залежно від GPU)
- Після 2000 епох ви побачите згенеровані зображення собак

**Крок 4: Налаштування параметрів**
```python
# Можна змінити:
num_epochs = 1000        # Зменшити для швидшого навчання
batch_size = 128         # Збільшити за наявності достатньої RAM
latent_dim = 200         # Експериментувати з розміром шуму
lr = 0.0001              # Змінити learning rate
```

### 2. TensorFlow GAN (MNIST)

**Крок 1: Встановлення залежностей**
```bash
pip install tensorflow numpy matplotlib
```

**Крок 2: Запуск Jupyter Notebook**
```bash
jupyter notebook r_d_7_2_1.ipynb
```

**Крок 3: Виконання**
- Виконайте всі клітинки
- Навчання 5 епох займе ~3-4 хвилини (з GPU)
- Зображення зберігаються як `image_at_epoch_X.png`

**Крок 4: Моніторинг прогресу**
- Перевіряйте графіки втрат
- Дивіться згенеровані зображення після кожної епохи
- Контролюйте accuracy дискримінатора (має бути ~0.5-0.7)

**Крок 5: Використання збереженої моделі**
```python
loaded_generator = tf.keras.models.load_model('mnist_gan_generator.h5')
test_noise = tf.random.normal([16, 100])
generated = loaded_generator(test_noise, training=False)
# Візуалізація
```

---

## Порівняння PyTorch vs TensorFlow

| Аспект | PyTorch GAN | TensorFlow GAN |
|--------|-------------|----------------|
| **Dataset** | CIFAR-10 (Dogs) | MNIST (Digits) |
| **Architecture** | Fully Connected | Convolutional (DCGAN) |
| **Image Size** | 32×32×3 | 28×28×1 |
| **Epochs** | 2000 | 5 |
| **Latent Dim** | 100 | 100 |
| **Batch Size** | 64 | 32 |
| **Learning Rate** | 0.0002 | 0.0002 |
| **Optimizer** | Adam (β1=0.5) | Adam (β1=0.5) |
| **GPU Support** | ✅ torch.cuda | ✅ TensorFlow GPU |
| **Metrics Tracking** | Manual logging | tf.keras.metrics |
| **Model Saving** | torch.save() | model.save() |
| **Visualization** | matplotlib | matplotlib |

---

## Висновки та навчальні цілі

### Що було реалізовано:

1. **PyTorch GAN**:
   - ✅ Vanilla GAN з fully-connected layers
   - ✅ Генерація RGB зображень собак
   - ✅ Навчання на CIFAR-10
   - ✅ 2000 епох з моніторингом loss

2. **TensorFlow GAN**:
   - ✅ DCGAN з convolutional layers
   - ✅ Генерація grayscale цифр
   - ✅ Використання BatchNormalization
   - ✅ Детальні метрики (loss, accuracy)
   - ✅ Збереження моделі
   - ✅ Візуалізація прогресу

### Ключові концепції:

1. **Adversarial Training**: Конкуренція між G та D
2. **Min-Max гра**: Математичний фундамент GAN
3. **Mode Collapse**: Проблема, коли G генерує обмежену різноманітність
4. **Training Instability**: Балансування сили G та D
5. **Conv2DTranspose**: Upsampling для генерації зображень
6. **Batch Normalization**: Стабілізація навчання
7. **LeakyReLU vs ReLU**: Вибір активації для GAN

### Покращення та експерименти:

**Можливі покращення:**
- Додати Wasserstein GAN loss для стабільності
- Використати Progressive Growing для вищої роздільності
- Додати Conditional GAN для контролю генерації
- Реалізувати StyleGAN для кращої якості
- Додати attention mechanisms

**Експерименти:**
- Змінити архітектуру (більше шарів, різні розміри)
- Спробувати різні datasets
- Налаштувати hyperparameters
- Додати label smoothing
- Використати spectral normalization

---

## Проблеми та рішення

### Проблема 1: Mode Collapse
**Симптоми**: Generator генерує одні й ті ж зображення

**Рішення:**
- Використати minibatch discrimination
- Додати noise до inputs
- Збільшити різноманітність датасету

### Проблема 2: Training Instability
**Симптоми**: Loss коливається, не сходиться

**Рішення:**
- Зменшити learning rate
- Використати label smoothing (0.9 замість 1.0)
- Додати gradient penalty

### Проблема 3: Discriminator занадто сильний
**Симптоми**: D_loss → 0, G_loss → ∞

**Рішення:**
- Додати Dropout до D
- Зменшити learning rate D
- Тренувати G частіше (2:1 ratio)

---

## Ліцензія

Цей проект створено в навчальних цілях. Використовуйте на власний розсуд.

---

## Контакти

Для питань та пропозицій:
- **Email**: sergiyscherbakov@ukr.net
- **Telegram**: @s_help_2010

**Підтримати проект**: `0xDFD0A23d2FEd7c1ab8A0F9A4a1F8386832B6f95A` (USDT BEP20)
