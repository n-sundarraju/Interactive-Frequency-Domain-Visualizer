import pygame
import pyaudio
import numpy as np
from scipy import signal


CHUNK = 1024
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 44100
WIDTH, HEIGHT = 1000, 500
FPS = 60


COLOR_BG = (15, 15, 14)
COLOR_PANEL = (26, 25, 22)
COLOR_ACCENT = (74, 124, 0)
COLOR_TEXT = (230, 229, 224)


class AudioDSP:
    def __init__(self):
        self.p = pyaudio.PyAudio()
        self.stream = self.p.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=RATE,
            input=True,
            frames_per_buffer=CHUNK
        )
        self.filter_type = 'allpass'
        self.cutoff = 10000
        self.zi = None

    def apply_filter(self, data):
        if self.filter_type == 'allpass':
            self.zi = None
            return data


        nyquist = 0.5 * RATE
        norm_cutoff = self.cutoff / nyquist


        if self.filter_type == 'lowpass':
            sos = signal.butter(4, norm_cutoff, 'lp', output='sos')
        elif self.filter_type == 'highpass':
            sos = signal.butter(4, norm_cutoff, 'hp', output='sos')
        elif self.filter_type == 'bandpass':

            low = (self.cutoff * 0.8) / nyquist
            high = (self.cutoff * 1.2) / nyquist
            sos = signal.butter(4, [low, high], 'bp', output='sos')
        else:
            return data


        if self.zi is None or self.zi.shape != (sos.shape[0], 2):
            self.zi = np.zeros((sos.shape[0], 2))

        filtered, self.zi = signal.sosfilt(sos, data, axis=0, zi=self.zi)
        return filtered

    def get_audio_data(self):
        try:
            raw_data = self.stream.read(CHUNK, exception_on_overflow=False)
            data = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32)

            filtered_data = self.apply_filter(data)


            fft_data = np.abs(np.fft.rfft(filtered_data))
            return fft_data
        except Exception as e:
            print(f"Audio Error: {e}")
            return np.zeros(CHUNK // 2 + 1)


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("DSP Audio Visualizer - Nakulan Sundarraju")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("monospace", 18)

    dsp = AudioDSP()

    running = True
    while running:
        screen.fill(COLOR_BG)


        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_1: dsp.filter_type = 'allpass'
                if event.key == pygame.K_2: dsp.filter_type = 'lowpass'
                if event.key == pygame.K_3: dsp.filter_type = 'highpass'
                if event.key == pygame.K_4: dsp.filter_type = 'bandpass'

                if event.key == pygame.K_UP: dsp.cutoff += 200
                if event.key == pygame.K_DOWN: dsp.cutoff = max(200, dsp.cutoff - 200)


        fft_results = dsp.get_audio_data()


        display_range = min(100, len(fft_results))
        bar_width = WIDTH // display_range

        for i in range(display_range):

            magnitude = fft_results[i] / 400000
            bar_height = min(HEIGHT * 0.6, magnitude * HEIGHT)


            color = (
                min(255, 120 + (i * 1)),
                min(255, 124 + (i * 2)),
                0
            )


            pygame.draw.rect(
                screen,
                color,
                (
                    int(i * bar_width),
                    int(HEIGHT - bar_height - 80),
                    int(bar_width - 2),
                    int(bar_height)
                )
            )

        pygame.draw.rect(screen, COLOR_PANEL, (0, HEIGHT - 80, WIDTH, 80))

        status_text = f"Filter: {dsp.filter_type.upper()} | Cutoff: {dsp.cutoff}Hz"
        controls_text = "Keys: [1] All-pass [2] Low-pass [3] High-pass [4] Band-pass | [UP/DOWN] Adjust Cutoff"

        text_surface = font.render(status_text, True, COLOR_ACCENT)
        screen.blit(text_surface, (20, HEIGHT - 60))

        ctrl_surface = font.render(controls_text, True, COLOR_TEXT)
        screen.blit(ctrl_surface, (20, HEIGHT - 35))

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
