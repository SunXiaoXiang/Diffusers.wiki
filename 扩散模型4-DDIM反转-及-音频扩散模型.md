DDIM反转

### 1.1 DDIM 回顾

前向过程：在给定时间 � ，噪声图像 �� 是原始图像 ( �0 ) 和噪声 ( � ) 的某种混合，即

��=���0+1−���

� 是一些具有单位方差的高斯噪声。�� 是在 DDPM 论文 中被混淆地称为 �¯ 的值，它随着时间的增加而减小，它都被定义在 diffuser 的 noise scheduler 中。

反向过程（采样、生成过程）：DDIM 的好处是可以跳步进行快速采样。在采样过程中，我们从时间步长 1000 的纯噪声开始，慢慢向时间步长 0 移动。为了计算采样轨迹中的下一个 � （ ��−1 ，因为我们从高 t 移动到低 � ），我们预测噪声 ( ��(��) ，这是我们模型的输出）并用它来计算预测的去噪图像 �0 (下式中第一项)。 然后我们使用这个预测在“指向 ��−1 的方向”上移动一小段距离。 最后，我们可以添加一些按 �� 缩放的额外噪声。 以下是论文中的相关部分，展示了这一点：

![](https://pic2.zhimg.com/80/v2-72ee7609e94beaa4f65f40a67ae27261_1440w.webp)

其代码如下
```python 
# Sample function (regular DDIM)
@torch.no_grad()
def sample(prompt, start_step=0, start_latents=None,
           guidance_scale=3.5, num_inference_steps=30,
           num_images_per_prompt=1, do_classifier_free_guidance=True,
           negative_prompt='', device=device):
  
    # Encode prompt
    text_embeddings = pipe._encode_prompt(
            prompt, device, num_images_per_prompt, do_classifier_free_guidance, negative_prompt
    )

    # Set num inference steps
    pipe.scheduler.set_timesteps(num_inference_steps, device=device)

    # Create a random starting point if we don't have one already
    if start_latents is None:
        start_latents = torch.randn(1, 4, 64, 64, device=device)
        start_latents *= pipe.scheduler.init_noise_sigma

    latents = start_latents.clone()

    for i in tqdm(range(start_step, num_inference_steps)):
    
        t = pipe.scheduler.timesteps[i]

        # expand the latents if we are doing classifier free guidance
        latent_model_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents
        latent_model_input = pipe.scheduler.scale_model_input(latent_model_input, t)

        # predict the noise residual

noise_pred = pipe.unet(latent_model_input, t, encoder_hidden_states=text_embeddings).sample

        # perform guidance
        if do_classifier_free_guidance:
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)


        # Normally we'd rely on the scheduler to handle the update step:
        # latents = pipe.scheduler.step(noise_pred, t, latents).prev_sample

        # Instead, let's do it ourselves:
        prev_t = max(1, t.item() - (1000//num_inference_steps)) # t-1
        alpha_t = pipe.scheduler.alphas_cumprod[t.item()]
        alpha_t_prev = pipe.scheduler.alphas_cumprod[prev_t]
        predicted_x0 = (latents - (1-alpha_t).sqrt()*noise_pred) / alpha_t.sqrt()
        direction_pointing_to_xt = (1-alpha_t_prev).sqrt()*noise_pred
        latents = alpha_t_prev.sqrt()*predicted_x0 + direction_pointing_to_xt

    # Post-processing
    images = pipe.decode_latents(latents)
    images = pipe.numpy_to_pil(images)

    return images
```

### 1.2 DDIM 反转 (Inversion) 

反转的目标是“反转”采样过程。 我们希望最终得到一个嘈杂的潜在图像，如果将其用作我们通常的采样过程的起点，则会生成原始图像。

下面的函数看起来与上面的DDIM采样函数类似，但我们以相反的方向移动时间步，从 �=0 开始，朝着越来越**高的噪声方向移动**。 我们不是更新潜在变量以降低噪声，而是估计预测噪声并使用它来撤消更新步骤（加噪），将它们从 � 移动到 �+1 。

为什么不直接使用 img2img 呢？何必去反转呢？ 我们不能只向输入图像添加噪声并使用新提示进行去噪吗？ 我们可以，但这将导致各处发生更剧烈的变化（如果我们添加大量噪音）或任何地方都没有足够的变化（如果我们添加较少的噪音）。 所以，反转是一个高效的解决方案。

```python
## Inversion
@torch.no_grad()
def invert(start_latents, prompt, guidance_scale=3.5, num_inference_steps=80,
           num_images_per_prompt=1, do_classifier_free_guidance=True,
           negative_prompt='', device=device):
  
    # Encode prompt
    text_embeddings = pipe._encode_prompt(
            prompt, device, num_images_per_prompt, do_classifier_free_guidance, negative_prompt
    )

    # latents are now the specified start latents
    latents = start_latents.clone()

    # We'll keep a list of the inverted latents as the process goes on
    intermediate_latents = []

    # Set num inference steps
    pipe.scheduler.set_timesteps(num_inference_steps, device=device)

    # Reversed timesteps <<<<<<<<<<<<<<<<<<<<
    timesteps = reversed(pipe.scheduler.timesteps)

    for i in tqdm(range(1, num_inference_steps), total=num_inference_steps-1):

        # We'll skip the final iteration
        if i >= num_inference_steps - 1: continue

        t = timesteps[i]

        # expand the latents if we are doing classifier free guidance
        latent_model_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents
        latent_model_input = pipe.scheduler.scale_model_input(latent_model_input, t)

        # predict the noise residual
        noise_pred = pipe.unet(latent_model_input, t, encoder_hidden_states=text_embeddings).sample

        # perform guidance
        if do_classifier_free_guidance:
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

        current_t = max(0, t.item() - (1000//num_inference_steps))#t
        next_t = t # min(999, t.item() + (1000//num_inference_steps)) # t+1
        alpha_t = pipe.scheduler.alphas_cumprod[current_t]
        alpha_t_next = pipe.scheduler.alphas_cumprod[next_t]

        # Inverted update step (re-arranging the update step to get x(t) (new latents) as a function of x(t-1) (current latents)
        latents = (latents - (1-alpha_t).sqrt()*noise_pred)*(alpha_t_next.sqrt()/alpha_t.sqrt()) + (1-alpha_t_next).sqrt()*noise_pred


        # Store
        intermediate_latents.append(latents)
            
    return torch.cat(intermediate_latents)
```

## 2 音频扩散

虽然我们可以直接创建一个音频信号的扩散模型（比如 [DiffWave: A Versatile Diffusion Model for Audio Synthesis](https://link.zhihu.com/?target=https%3A//arxiv.org/abs/2009.09761)），但是更简单的一个方式是使用 spectrogram 频谱图，来创建扩散模型（比如 [Riffusion](https://link.zhihu.com/?target=https%3A//www.riffusion.com/about)）。

![](https://pic4.zhimg.com/80/v2-11ce51c02fdb8a8ebfe8fa46fb193a5b_1440w.webp)

我们将音频信号通过 pipe.mel 可以得到

![](https://pic1.zhimg.com/80/v2-3efa89111d932e926fdd38393071e1ec_1440w.webp)

这张图，横轴是时间，纵轴从下到上是频率，我们可以看到黑色代表频率强度高的地方。

下面我们来微调一个 Rifussion:

导入数据

```python
from datasets import load_dataset
dataset = load_dataset('lewtun/music_genres', split='train')
dataset
```
进行转换、配置

```python
resampler = AT.Resample(sample_rate_dataset, sample_rate_pipeline, dtype=torch.float32)
to_t = IT.ToTensor()

def to_image(audio_array):
  audio_tensor = torch.tensor(audio_array).to(torch.float32)
  audio_tensor = resampler(audio_tensor)
  pipe.mel.load_audio(raw_audio=np.array(audio_tensor))
  num_slices = pipe.mel.get_number_of_slices()
  slice_idx = random.randint(0, num_slices-1) # Pic a random slice each time (excluding the last short slice)
  im = pipe.mel.audio_slice_to_image(slice_idx) 
  return im

def collate_fn(examples):
  # to image -> to tensor -> rescale to (-1, 1) -> stack into batch
  audio_ims = [to_t(to_image(x['audio']['array']))*2-1 for x in examples]
  return torch.stack(audio_ims)

# Create a dataset with only the 'Chiptune / Glitch' genre of songs
batch_size = 4 # 4 on colab, 12 on A100
chosen_genre = 'Electronic' # <<< Try training on different genres <<<
indexes = [i for i, g in enumerate(dataset['genre']) if g == chosen_genre]
filtered_dataset = dataset.select(indexes)
dl = torch.utils.data.DataLoader(filtered_dataset.shuffle(), batch_size=batch_size, collate_fn=collate_fn, shuffle=True)
batch = next(iter(dl))
print(batch.shape)
```
训练
```python
epochs = 3
lr = 1e-4

pipe.unet.train()
pipe.scheduler.set_timesteps(1000)
optimizer = torch.optim.AdamW(pipe.unet.parameters(), lr=lr)

for epoch in range(epochs):
    for step, batch in tqdm(enumerate(dl), total=len(dl)):
        
        # Prepare the input images
        clean_images = batch.to(device)
        bs = clean_images.shape[0]

        # Sample a random timestep for each image
        timesteps = torch.randint(
            0, pipe.scheduler.num_train_timesteps, (bs,), device=clean_images.device
        ).long()

        # Add noise to the clean images according to the noise magnitude at each timestep
        noise = torch.randn(clean_images.shape).to(clean_images.device)
        noisy_images = pipe.scheduler.add_noise(clean_images, noise, timesteps)

        # Get the model prediction
        noise_pred = pipe.unet(noisy_images, timesteps, return_dict=False)[0]

        # Calculate the loss
        loss = F.mse_loss(noise_pred, noise)
        loss.backward(loss)

        # Update the model parameters with the optimizer
        optimizer.step()
        optimizer.zero_grad()
```
训练好后加载它（直接加载它）
```python
# OR: Load the version I trained earlier
pipe = DiffusionPipeline.from_pretrained("johnowhitaker/Electronic_test"
```
获取更长的音频
```python
# Make a longer sample by passing in a starting noise tensor with a different shape
noise = torch.randn(1, 1, pipe.unet.sample_size[0], pipe.unet.sample_size[1]*4).to(device)
output = pipe(noise=noise)
display(output.images[0])
display(Audio(output.audios[0], rate=22050))
```
Riffusion的第一个输出是音频，第二个输出才是 spectrogram。
```python
# The audio array
output.audios[0].shape
# (1, 130560)
# The output image (spectrogram)
output.images[0].size
(256, 256)
```
### 3.1 通过蒸馏快速采样

渐进蒸馏是一种采用现有扩散模型并使用它来训练需要更少推理步骤的新版本模型的技术。 “学生”模型是根据“教师”模型的权重初始化的。 在训练期间，教师模型执行两个采样步骤，学生模型尝试在一个步骤中匹配结果预测。 这个过程可以重复多次，前一次迭代的学生模型成为下一阶段的老师。 结果是一个模型可以用比原始教师模型少得多的步骤（通常是 4 或 8 个）生成不错的样本。

![](https://pic1.zhimg.com/80/v2-513f18ec044927248959dc05e6dbb6e8_1440w.webp)

- [Progressive Distillation For Fast Sampling Of Diffusion Models  
    渐进式蒸馏，用于扩散模型的快速采样](https://link.zhihu.com/?target=http%3A//arxiv.org/abs/2202.00512)
- [On Distillation Of Guided Diffusion Models  
    关于引导扩散模型的蒸馏](https://link.zhihu.com/?target=http%3A//arxiv.org/abs/2210.03142)

### 3.2 加强训练

人们还开发了一些额外的技巧来改进扩散模型训练。

![](https://pic4.zhimg.com/80/v2-333037b14adb740847f599cd8ddbcf77_1440w.webp)

Key training improvements:  
主要培训改进：

- Tuning the noise schedule, loss weighting and sampling trajectories for more efficient training. An excellent paper exploring some of these design choices is [Elucidating the Design Space of Diffusion-Based Generative Models](https://link.zhihu.com/?target=http%3A//arxiv.org/abs/2206.00364) by Karras et al.  
    调整噪声计划、损失加权和采样轨迹，以实现更高效的训练。Karras 等人撰写的一篇探索这些设计选择的优秀论文是 Elucidating the Design Space of Diffusion-Based Generative Models。
- Training on diverse aspect ratios, as described in [this video from the course launch event](https://link.zhihu.com/?target=https%3A//www.youtube.com/watch%3Fv%3Dg6tIUrMvOec).  
    关于不同纵横比的培训，如课程发布会的这段视频所述。
- Cascaded diffusion models, training one model at low resolution and then one or more super-res models. Used in DALLE-2, Imagen and more for high-resolution image generation.  
    级联扩散模型，以低分辨率训练一个模型，然后训练一个或多个超分辨率模型。用于 DALLE-2、Imagen 等，用于生成高分辨率图像。
- Better conditioning, incorporating rich text embeddings ([Imagen](https://link.zhihu.com/?target=https%3A//arxiv.org/abs/2205.11487) uses a large language model called T5) or multiple types of conditioning ([eDiffi](https://link.zhihu.com/?target=http%3A//arxiv.org/abs/2211.01324)).  
    更好的条件反射，结合富文本嵌入（Imagen 使用称为 T5 的大型语言模型）或多种类型的条件反射 （eDiffi）。
- 'Knowledge Enhancement' - incorporating pre-trained image captioning and object detection models into the training process to create more informative captions and produce better performance ([ERNIE-ViLG 2.0](https://link.zhihu.com/?target=http%3A//arxiv.org/abs/2210.15257)).  
    “知识增强”——将预先训练的图像字幕和对象检测模型整合到训练过程中，以创建信息量更大的字幕并产生更好的性能 （ERNIE-ViLG 2.0）。
- 'Mixture of Denoising Experts' (MoDE) - training different variants of the model ('experts') for different noise levels as illustrated in the image above from the [ERNIE-ViLG 2.0 paper](https://link.zhihu.com/?target=http%3A//arxiv.org/abs/2210.15257).  
    “去噪专家的混合”（MoDE） - 针对不同的噪声水平训练模型的不同变体（“专家”），如上图所示，来自 ERNIE-ViLG 2.0 论文。

摘录自
 [Hugging Face Unit 4: Going Further with Diffusion Models](https://link.zhihu.com/?target=https%3A//github.com/huggingface/diffusion-models-class/tree/main/unit4%23unit-4-going-further-with-diffusion-models)