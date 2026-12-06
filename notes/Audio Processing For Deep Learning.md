
An **audio signal** is a representation of sound that describes how its amplitude (air pressure variation or signal strength) changes over time. In digital audio, this is represented as a sequence of discrete amplitude values.

**Amplitude:** The strength of an audio signal at a particular instant. It influences how loud we perceive the sound to be.

**Frequency:** The number of complete wave cycles occurring per second. It is measured in Hertz (Hz) and determines the pitch of a pure tone.

## Loading Audio File

```python
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt

audio, sr = librosa.load("audio.wav", sr=44100)
```

#### Sample Rate (sr)

Sound in the real world is continuous, meaning its amplitude can change continuously over time. However, computers cannot store infinitely many values. Therefore, we use sampling to convert the continuous signal into discrete amplitude values.

The **sampling rate** specifies how many amplitude samples are captured per second.

For example:

**sr = 22050:** 22,050 samples per second.

**sr = 44100:** 44,100 samples per second (44.1 kHz).

Higher sample rates capture more samples per second and allow us to represent higher frequency components of the original signal.

The duration of an audio signal can be calculated using:

$$  
\text{Duration} = \frac{\text{Number of Samples}}{\text{Sample Rate}}  
$$

```python
duration = len(audio) / sr
```

#### Nyquist Frequency

But why do we commonly use sampling rates such as 44.1 kHz for music?

According to the **Nyquist Shannon Sampling Theorem**, our sampling rate must be greater than twice the highest frequency we want to capture.

$$  
f_s > 2f_{\max}  
$$

The Nyquist frequency is given by:

$$  
f_{\text{Nyquist}} = \frac{sr}{2}  
$$

Human hearing typically extends up to approximately 20,000 Hz. Therefore, a sampling rate of 44,100 Hz allows us to capture nearly the entire audible frequency range.

For speech processing, we often use lower sampling rates such as 16 kHz or 24 kHz because much of the important speech information is concentrated at lower frequencies.

#### Aliasing

What happens if our sampling rate is insufficient to represent a particular frequency?

The higher frequency may incorrectly appear as a lower frequency in the sampled signal. This phenomenon is called **aliasing**.

For example, a 40 Hz signal sampled at 50 Hz will appear as a 10 Hz signal.

This is why we need to be careful when reducing the sampling rate of an audio signal. Proper downsampling involves filtering out frequencies that cannot be represented at the new sampling rate.

## Representation of Audio

#### Waveform Representation (Time Domain)

```python
librosa.display.waveshow(audio, sr=sr)
plt.show()
```

!
![Waveform](../images/psvsAkZxSl2bD0MG3LWqGs-vMVsunQjD-IHeFh57pM7YmjkNgkN-tNM8jj6IWF8hw1HDVcBqiUQ6bGmMYbJ_kSSQuNAXdkPCKeBh8OlXCRoXRhpzO7i6ZGKaSWpcTRUjmP1ts_1NIr2QpsXtZN5gzr2O2ayCTcG_8wpLk5i64hX-hZKRb9GRsbq8qhYfex.jpg)

A waveform is a visual representation of an audio signal that shows how its amplitude changes over time.

**X axis:** Time

**Y axis:** Amplitude

However, as we can see, a simple waveform representation does not allow us to easily visualize or interpret the individual frequency components of an audio signal. All these frequencies are combined into a single amplitude value at every instant.

Human hearing is sensitive to both amplitude and frequency. A low 100 Hz bass hum and a sharp 4,000 Hz whistle can both have an amplitude of 0.5, yet sound completely different.

So capturing the frequency representation becomes crucial for understanding audio signals.

#### Fast Fourier Transform (FFT) (Frequency Domain)

The Fast Fourier Transform (FFT) is an efficient algorithm used to compute the Discrete Fourier Transform (DFT), which converts a signal from the time domain into the frequency domain.

The basic idea is to decompose a complex audio signal into a combination of sinusoidal waves of different frequencies, magnitudes and phases.

**X axis:** Frequency

**Y axis:** Magnitude

![Fourier Transform](../images/3-s2.0-B9780128212042000933-f00093-02-9780128212042.jpg)

The FFT graph shows us that the above waveform is made up of three sinusoidal components:

**50 Hz:** Amplitude 1

**150 Hz:** Amplitude 3

**300 Hz:** Amplitude 6

When these three individual waves are added together in the time domain, they combine to form the complex waveform shown at the top.

```python
fft = np.fft.rfft(audio)

frequencies = np.fft.rfftfreq(
    len(audio), d=1/sr
)

magnitude = np.abs(fft)

plt.plot(frequencies, magnitude)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.show()
```

The Fourier Transform returns complex values rather than just magnitudes. These values contain information about both the magnitude and phase of the individual frequency components.

For real valued audio signals, the positive and negative frequency components of the Fourier Transform form complex conjugate pairs. Therefore, the negative frequencies contain redundant information.

This is why we generally work with only the nonnegative frequency components using functions such as `rfft()`.

#### Inverse Fourier Transform

Can we convert the frequency representation back into the original waveform?

Yes, we can perform the Inverse Fourier Transform using the complex values obtained from the Fourier Transform.

```python
fft = np.fft.rfft(audio)

reconstructed_audio = np.fft.irfft(
    fft, n=len(audio)
)
```

As long as we preserve the complex frequency information, we can reconstruct the original signal up to numerical precision.

#### Limitation of FFT

A single FFT is useful when we want to understand the overall frequency content of a signal, particularly when the frequencies remain relatively constant.

However, real audio such as speech and music is nonstationary, meaning its frequency content continuously changes over time.

For example, if someone says "see cat", the sound shifts rapidly from the high frequency hiss of "s" to the vowel sound of "ee", followed by the different sounds in "cat".

If we compute a single FFT of the entire audio, we obtain information about the frequencies present throughout the signal, but we cannot directly identify when each frequency occurred.

So what we need is a representation that captures both time and frequency information.

## Short Time Fourier Transform (STFT)

A waveform gives us time and amplitude, while the magnitude of an FFT gives us frequency and magnitude. Both representations are missing a piece of information that we want to visualize.

Combining time and frequency information into a single representation is the idea behind the **Short Time Fourier Transform (STFT)**.

But how do we achieve this?

Instead of performing FFT on the entire audio signal, we divide the audio into multiple small, overlapping frames and perform FFT on each frame individually.

Since each frame represents a small interval of time, we now know not only which frequencies are present but also approximately when they are present.

```python
D = librosa.stft(
    audio,
    n_fft=1024,
    hop_length=256
)
```

#### N_FFT and Hop Length

**N_FFT:** Specifies the number of points used to compute each FFT. By default, the window length is equal to `n_fft`, meaning it determines how many audio samples we analyse at a time.

**Hop Length:** Specifies how many samples we slide the window forward before performing the next FFT.

For example, consider `n_fft = 1024` and `hop_length = 256`.

The first frame contains samples 0 to 1023.

The second frame contains samples 256 to 1279.

The third frame contains samples 512 to 1535.

As we can see, consecutive frames overlap by 768 samples, which is 75% of the window length.

We keep some overlapping because without overlapping frames, short sound events occurring near frame boundaries may be poorly represented. Overlapping provides smoother temporal coverage and supports accurate audio reconstruction when combined with an appropriate window function.

#### Window Function

When we extract a small frame from an audio signal, we may abruptly cut the waveform at both ends. These abrupt boundaries can introduce unwanted effects in the frequency representation, known as spectral leakage.

To reduce this, we multiply each frame by a window function before performing FFT.

A commonly used window function is the **Hann Window**, which gradually reduces the amplitude towards both ends of the frame.

Librosa uses the Hann window by default when performing STFT.

#### Output of STFT

The output of STFT is essentially a **2D matrix of complex numbers**, where each complex number represents a particular frequency component at a particular time frame.

Each complex number is represented as:

$$  
Z = a + jb  
$$

**a:** Real component

**b:** Imaginary component

**j:** Imaginary unit

But why complex numbers instead of simple real numbers?

Because every frequency component requires two pieces of information to be represented completely: **Magnitude and Phase**.

The magnitude tells us how strong a particular frequency component is.

$$  
|Z| = \sqrt{a^2+b^2}  
$$

The phase tells us how the frequency component is shifted relative to a reference.

$$  
\phi = \operatorname{atan2}(b,a)  
$$

Two sinusoidal waves can have the same frequency and magnitude but different phases.

When multiple waves are combined, their phases determine whether the waves reinforce or cancel each other. Therefore, phase information is important for accurately reconstructing the original waveform.

```python
D = librosa.stft(
    audio,
    n_fft=1024,
    hop_length=256
)

magnitude = np.abs(D)
phase = np.angle(D)

real = D.real
imaginary = D.imag
```

Both real and imaginary components together contain the same information as magnitude and phase.

#### Understanding the STFT Dimensions

Consider a 2 second audio signal sampled at 24,000 Hz.

```python
sr = 24000
n_fft = 1024
hop_length = 256
duration = 2
```

The total number of audio samples is:

$$  
24000 \times 2 = 48000  
$$

Since we are working with a real valued audio signal, the number of nonnegative frequency bins is:

$$  
\text{Frequency Bins} = \frac{N_{FFT}}{2}+1  
$$

$$  
= 513  
$$

With the default centred STFT, the number of time frames is:

$$  
\text{Time Frames} =  
\left\lfloor \frac{48000}{256} \right\rfloor+1  
=188  
$$

Therefore, our STFT representation has the following shape:

```
Waveform: (48000,)

Complex STFT: (513, 188)
```

If we want to pass this representation into a conventional neural network, we can separate the real and imaginary components into two channels.

```python
spectrogram = np.stack(
    [D.real, D.imag],
    axis=0
)
```

The resulting shape for our example becomes:

```python
(2, 513, 188)
```

The first channel contains the real values, while the second channel contains the imaginary values.

This allows us to use architectures such as CNNs and U Nets without discarding phase information.

#### Inverse Short Time Fourier Transform (ISTFT)

Just like we can perform the inverse of a regular Fourier Transform, we can also perform the inverse of an STFT.

ISTFT converts the complex time and frequency representation back into a waveform.

```python
reconstructed_audio = librosa.istft(
    D,
    n_fft=1024,
    hop_length=256,
    length=len(audio)
)
```

For accurate reconstruction, we need both magnitude and phase information, along with matching STFT and ISTFT parameters.

## Spectrograms

A spectrogram is a visual representation of an audio signal that shows how its frequency content changes over time using the STFT.

Since the output of STFT contains complex numbers, we generally extract only the **magnitude information** to create a magnitude spectrogram.

$$  
|Z| = \sqrt{a^2+b^2}  
$$

![Spectrogram](../images/Spectrogram2023Featured.jpg)

We represent this information using three visual dimensions.

**X axis:** Time

**Y axis:** Frequency

**Color intensity:** Magnitude or power of the frequency component

```python
D = librosa.stft(
    audio,
    n_fft=1024,
    hop_length=256
)

magnitude = np.abs(D)

magnitude_db = librosa.amplitude_to_db(
    magnitude,
    ref=np.max
)

librosa.display.specshow(
    magnitude_db,
    sr=sr,
    hop_length=256,
    x_axis="time",
    y_axis="linear"
)

plt.colorbar()
plt.show()
```

But why convert magnitude into decibels?

Audio signals can have frequency components with vastly different magnitudes. If we visualize their raw magnitude values, stronger frequency components may dominate the spectrogram, making weaker components difficult to observe.

Using a logarithmic scale (decibels) makes weaker frequency components easier to visualize alongside stronger ones.

For magnitude values:

$$  
dB = 20\log_{10}\left(\frac{A}{A_{ref}}\right)  
$$

For power values:

$$  
dB = 10\log_{10}\left(\frac{P}{P_{ref}}\right)  
$$

This is why Librosa provides two different functions, `amplitude_to_db()` and `power_to_db()`.

**However, there is a limitation.**

Since we only use magnitude information to create a magnitude spectrogram, we discard the phase information.

Therefore, although a magnitude spectrogram is useful for visualization and analysis, it does not contain all the information needed to exactly reconstruct the original audio signal.

## Mel Spectrogram

A regular spectrogram represents frequencies on a linear scale. However, humans do not perceive frequencies linearly.

For example, the difference between 100 Hz and 200 Hz feels much more significant to us than the difference between 10,100 Hz and 10,200 Hz, even though the absolute frequency difference is 100 Hz in both cases.

In the first case, the frequency has doubled, while in the second case, the relative change is very small.

To represent frequencies in a way that better approximates human pitch perception, we use the **Mel Scale**.

#### Mel Scale

The Mel scale is a perceptual frequency scale that provides finer resolution at lower frequencies and coarser resolution at higher frequencies.

One commonly used conversion from Hertz to Mel is:

$$  
m = 2595\log_{10}\left(1+\frac{f}{700}\right)  
$$

![Mel Scale](../images/images.png)

As we can see, the Mel scale expands lower frequencies and compresses higher frequencies relative to a linear scale.

#### Mel Filter Banks

But how do we actually convert a regular spectrogram into a Mel spectrogram?

Instead of directly using every frequency bin obtained from the STFT, we combine neighbouring frequency bins using a set of overlapping filters called **Mel filter banks**.

These filters are narrower at lower frequencies and wider at higher frequencies.

A Mel spectrogram usually contains fewer frequency bands compared to the original STFT frequency bins.

For example, we can convert 513 STFT frequency bins into 128 Mel bands.

```
STFT Spectrogram: (513, 188)

Mel Spectrogram:  (128, 188)
```

Instead of allocating equal resolution to all frequencies, it allocates more resolution to lower frequencies and less resolution to higher frequencies, approximately matching human pitch perception.

This reduces the dimensionality of the representation while retaining perceptually relevant frequency information.

```python
mel = librosa.feature.melspectrogram(
    y=audio,
    sr=sr,
    n_fft=1024,
    hop_length=256,
    n_mels=128
)

mel_db = librosa.power_to_db(
    mel,
    ref=np.max
)

librosa.display.specshow(
    mel_db,
    sr=sr,
    hop_length=256,
    x_axis="time",
    y_axis="mel"
)

plt.colorbar()
plt.show()
```

**n_mels:** Determines how many Mel frequency bands we want in the resulting representation. More Mel bands generally retain more frequency detail, while fewer bands provide a more compact representation.

There are also slightly different definitions of the Mel scale, such as HTK and Slaney. The formula shown above corresponds to the HTK formulation, while Librosa uses Slaney by default.

![STFT vs Mel Spectrograms](../images/STFT%20vs%20Mel%20Spectrograms.png)

As we can see, the Mel spectrogram looks somewhat stretched, compressed and smoother compared to the regular spectrogram.

This happens because we are changing the frequency scale and combining neighbouring frequency components. The original audio itself has not changed, only its representation.

## Reconstructing Audio from Spectrograms

As we discussed earlier, a magnitude spectrogram does not contain phase information, and a Mel spectrogram additionally combines multiple frequency bins.

So how do we reconstruct audio if we only have these representations?

#### Griffin Lim Algorithm

The Griffin Lim algorithm is an iterative algorithm used to estimate the missing phase information from a magnitude spectrogram.

The basic idea is to start with an estimated phase, combine it with the original magnitude and perform ISTFT to obtain a waveform.

We then perform STFT on the reconstructed waveform to obtain an updated phase estimation. We retain this new phase while replacing the magnitude with the original magnitude spectrogram.

By repeating this process multiple times, we obtain an approximate reconstruction of the audio.

```python
reconstructed_audio = librosa.griffinlim(
    magnitude,
    n_iter=100,
    hop_length=256,
    n_fft=1024,
    length=len(audio)
)
```

However, this algorithm does not guarantee recovery of the original phase or waveform.

#### Reconstruction from Mel Spectrograms

Griffin Lim works with linear frequency spectrograms rather than Mel spectrograms.

Therefore, we first need to approximate the original linear frequency spectrogram from the Mel representation and then apply Griffin Lim to estimate the missing phase.

```python
reconstructed_audio = librosa.feature.inverse.mel_to_audio(
    mel,
    sr=sr,
    n_fft=1024,
    hop_length=256,
    n_iter=100,
    length=len(audio)
)
```

Since we have lost both phase information and some frequency detail, the reconstructed audio may differ from the original audio.

#### Vocoders

Instead of using an iterative mathematical algorithm such as Griffin Lim, we can also train neural networks to generate audio waveforms from representations such as Mel spectrograms.

These neural networks are commonly called **neural vocoders**.

An example is HiFi GAN.

They are widely used in speech synthesis and voice cloning systems, where a model first predicts a Mel spectrogram and a vocoder converts it into an audio waveform.

## Representation Based on the Task

For tasks where the objective is to **understand an audio signal rather than reconstruct it**, we generally prefer magnitude spectrograms or Mel spectrograms.

For example, in audio classification or speech recognition, our objective is to understand what the sound represents or conveys. We do not necessarily need all the information required to reconstruct the original audio signal.

Mel spectrograms provide a more compact representation while retaining much of the perceptually relevant frequency information.

However, for tasks where **accurate audio reconstruction is required**, such as speech denoising and stem separation, it is often preferable to use the complex STFT representation or directly work with the waveform.

The complex STFT preserves both magnitude and phase information, allowing us to reconstruct the audio without having to estimate the missing phase separately.

Audio generation and voice cloning are slightly different. Many such systems work with Mel spectrograms and use a separate neural vocoder to generate the actual waveform.

Ultimately, the choice of representation depends on what we want our neural network to learn and how much information we need to preserve from the original audio signal.