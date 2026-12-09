# Step 59 tuner: Fourier spectra under the crop panes

Date: 2026-11-18. User request: "in the top image display I also want to see the Fourier transformation of raw, A, B,
and removed by A below the existing tiles".

## Spectra
- `POST /api/crop` returns, next to each crop PNG it already returns, a spectrum PNG: `raw_fft`, `a_fft`, `b_fft`
  (try or compare stack), `removed_fft` (raw - A).
- Each spectrum is computed from that pane's crop as shown: the crop is mapped to its pane's display range
  (0 = low, 1 = high, float32; removed uses the raw display range width, centred on 0) so raw, a try and the compare
  stack are in the same units; mean-subtracted; multiplied by a 2-D Hann window; FFT; magnitude; fftshift (zero
  frequency in the centre); log10(1 + |F|).
- One display range for all four spectra of a crop: p0.5 to p99.95 of the raw spectrum, so the panes compare directly
  and the removed spectrum shows where energy was taken out (vertical stripes sit on the horizontal line through the
  centre).
- Same size as the crop; computed only for the panes that are present; a failure in one spectrum leaves the others and
  the crops intact (`<pane>_fft_error`).

## Page
- A second row of four panes under the crop row: "raw spectrum", "A spectrum", "B spectrum", "removed by A spectrum",
  aligned with the crops above, same width, labelled with the shared range; a small note that the centre is zero
  frequency and the horizontal line through it holds vertical stripes.

## Testing
- Unit: synthetic vertical stripes put their energy on the centre row of the spectrum; a flat image gives a flat
  spectrum; a removed image of pure stripes has its energy on the centre row; shared range; a missing B gives no b_fft.
- Page static check for the four spectrum panes.
