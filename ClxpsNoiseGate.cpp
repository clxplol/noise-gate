// Clxps Noise Gate - Made by Clxp
// Single-file VST2 plugin. No JUCE, no Steinberg SDK: the VST2 ABI structs are declared below.
// Windows only (Win32 + GDI GUI). Build: see .github/workflows/build.yml

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <algorithm>
#if defined(__SSE__)
#include <xmmintrin.h>
#endif

//============================================================ VST2 ABI (own headers)
struct AEffect;
typedef intptr_t (*AudioMasterCb)(AEffect*, int32_t opcode, int32_t index, intptr_t value, void* ptr, float opt);
typedef intptr_t (*DispatcherCb)(AEffect*, int32_t opcode, int32_t index, intptr_t value, void* ptr, float opt);
typedef void (*ProcessCb)(AEffect*, float** in, float** out, int32_t frames);
typedef void (*SetParamCb)(AEffect*, int32_t index, float value);
typedef float (*GetParamCb)(AEffect*, int32_t index);

struct AEffect
{
    int32_t magic;              // 'CcnK'
    DispatcherCb dispatcher;
    ProcessCb process;          // deprecated
    SetParamCb setParameter;
    GetParamCb getParameter;
    int32_t numPrograms, numParams, numInputs, numOutputs;
    int32_t flags;
    intptr_t resvd1, resvd2;
    int32_t initialDelay;
    int32_t realQualities, offQualities;
    float ioRatio;
    void* object;
    void* user;
    int32_t uniqueID;
    int32_t version;
    ProcessCb processReplacing;
    void (*processDoubleReplacing)(AEffect*, double**, double**, int32_t);
    char future[56];
};

struct ERect { int16_t top, left, bottom, right; };

static int32_t makeMagic() { return ('C' << 24) | ('c' << 16) | ('n' << 8) | 'K'; }

enum
{
    effOpen = 0, effClose = 1, effSetProgram = 2, effGetProgram = 3, effSetProgramName = 4,
    effGetProgramName = 5, effGetParamLabel = 6, effGetParamDisplay = 7, effGetParamName = 8,
    effSetSampleRate = 10, effSetBlockSize = 11, effMainsChanged = 12,
    effEditGetRect = 13, effEditOpen = 14, effEditClose = 15, effEditIdle = 19,
    effGetChunk = 23, effSetChunk = 24,
    effGetEffectName = 45, effGetVendorString = 47, effGetProductString = 48,
    effGetVendorVersion = 49, effCanDo = 51, effGetVstVersion = 58
};
enum { effFlagsHasEditor = 1, effFlagsCanReplacing = 1 << 4, effFlagsProgramChunks = 1 << 5 };
enum { audioMasterAutomate = 0 };

//============================================================ parameters
enum
{
    P_THRESH, P_RANGE, P_ATTACK, P_HOLD, P_RELEASE, P_DENOISE, P_HPF, P_OUT,
    P_GATE, P_DN, P_LISTEN, P_COUNT
};
struct PInfo { const char* name; const char* unit; float lo, hi, skew, def; };
static const PInfo PI[P_COUNT] = {
    { "THRESHOLD", "dB", -80, 0, 1, -45 },   { "RANGE", "dB", -80, 0, 1, -60 },
    { "ATTACK", "ms", 0.1f, 100, 2, 2 },     { "HOLD", "ms", 0, 500, 2, 80 },
    { "RELEASE", "ms", 5, 1500, 2, 200 },    { "NOISE REMOVE", "%", 0, 100, 1, 40 },
    { "LOW CUT", "Hz", 20, 500, 2, 80 },     { "OUTPUT", "dB", -24, 12, 1, 0 },
    { "GATE", "", 0, 1, 1, 1 },              { "NOISE REMOVER", "", 0, 1, 1, 1 },
    { "LISTEN REMOVED", "", 0, 1, 1, 0 }
};
static float toReal (int i, float n) { return PI[i].lo + (PI[i].hi - PI[i].lo) * powf (n, PI[i].skew); }
static float toNorm (int i, float v)
{
    float t = (v - PI[i].lo) / (PI[i].hi - PI[i].lo);
    return powf (std::min (1.f, std::max (0.f, t)), 1.f / PI[i].skew);
}

//============================================================ DSP
static const int ORDER = 10, FN = 1 << ORDER, HOP = FN / 2, BINS = FN / 2 + 1;

static void fft (float* re, float* im, bool inverse)
{
    for (int i = 1, j = 0; i < FN; ++i)
    {
        int bit = FN >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { std::swap (re[i], re[j]); std::swap (im[i], im[j]); }
    }
    for (int len = 2; len <= FN; len <<= 1)
    {
        float ang = 2.f * 3.14159265f / (float) len * (inverse ? 1.f : -1.f);
        float wr = cosf (ang), wi = sinf (ang);
        for (int i = 0; i < FN; i += len)
        {
            float cr = 1, ci = 0;
            for (int k = 0; k < len / 2; ++k)
            {
                int a = i + k, b = i + k + len / 2;
                float tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
                re[b] = re[a] - tr; im[b] = im[a] - ti;
                re[a] += tr; im[a] += ti;
                float nr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nr;
            }
        }
    }
    if (inverse) for (int i = 0; i < FN; ++i) { re[i] /= FN; im[i] /= FN; }
}

struct Denoiser
{
    float win[FN], inR[FN], outR[FN], noise[BINS], gs[BINS], re[FN], im[FN];
    int wp, cnt;
    Denoiser()
    {
        for (int i = 0; i < FN; ++i) win[i] = sqrtf (0.5f - 0.5f * cosf (6.2831853f * i / FN));
        reset();
    }
    void reset()
    {
        memset (inR, 0, sizeof inR); memset (outR, 0, sizeof outR);
        for (int k = 0; k < BINS; ++k) { noise[k] = 1e-4f; gs[k] = 1.f; }
        wp = 0; cnt = 0;
    }
    // returns denoised sample; 'dry' receives the input delayed by the same latency
    float process (float x, float amount, float& dry)
    {
        inR[wp] = x;
        wp = (wp + 1) % FN;
        if (++cnt >= HOP) { cnt = 0; frame (amount); }
        float y = outR[wp]; outR[wp] = 0;
        dry = inR[wp];
        return y;
    }
    void frame (float amount)
    {
        for (int i = 0; i < FN; ++i) { re[i] = inR[(wp + i) % FN] * win[i]; im[i] = 0; }
        fft (re, im, false);
        const float alpha = 1.f + 2.5f * amount, floorG = 1.f - 0.92f * amount;
        for (int k = 0; k < BINS; ++k)
        {
            float mag = sqrtf (re[k] * re[k] + im[k] * im[k]) + 1e-9f;
            float& n = noise[k];
            if (mag < n) n += 0.3f * (mag - n); else n *= 1.003f;
            if (n < 1e-6f) n = 1e-6f;
            float g = 1.f - alpha * n / mag;
            g = std::min (1.f, std::max (floorG, g));
            float& s = gs[k];
            s += (g > s ? 0.5f : 0.25f) * (g - s);
            re[k] *= s; im[k] *= s;
            if (k > 0 && k < FN / 2) { re[FN - k] = re[k]; im[FN - k] = -im[k]; }
        }
        fft (re, im, true);
        for (int i = 0; i < FN; ++i) outR[(wp + i) % FN] += re[i] * win[i];
    }
};

struct HPF
{
    float b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0, z1 = 0, z2 = 0;
    void set (float fs, float f)
    {
        float w = 6.2831853f * f / fs, c = cosf (w), s = sinf (w), al = s / (2.f * 0.707f), a0 = 1 + al;
        b0 = (1 + c) / 2 / a0; b1 = -(1 + c) / a0; b2 = b0; a1 = -2 * c / a0; a2 = (1 - al) / a0;
    }
    float run (float x)
    {
        float y = b0 * x + z1; z1 = b1 * x - a1 * y + z2; z2 = b2 * x - a2 * y; return y;
    }
};

//============================================================ plugin
struct Plugin
{
    AEffect eff;
    AudioMasterCb master;
    float p[P_COUNT];
    double fs = 44100;
    Denoiser dn[2];
    HPF hp[2];
    float smEnv = 0, gain = 1;
    int holdCnt = 0;
    bool open = false;
    volatile float inLevel = 0, gateGain = 1;
    HWND hwnd = nullptr;
    char programName[32] = "Default";
};

static void setParam (Plugin* pl, int i, float n)
{
    pl->p[i] = std::min (1.f, std::max (0.f, n));
}

static void processReplacing (AEffect* e, float** in, float** out, int32_t frames)
{
    Plugin* pl = (Plugin*) e->object;
    if (!pl || !in || !out || frames <= 0) return;
    float* inB[2]  = { in[0],  in[1]  ? in[1]  : in[0]  };
    float* outB[2] = { out[0], out[1] ? out[1] : out[0] };
    if (!inB[0] || !outB[0]) return;
    in = inB; out = outB;
    float* P = pl->p;
    const float thr = toReal (P_THRESH, P[P_THRESH]);
    const float rng = powf (10.f, toReal (P_RANGE, P[P_RANGE]) / 20.f);
    const float fs = (float) pl->fs;
    const float atk = expf (-1.f / (0.001f * toReal (P_ATTACK, P[P_ATTACK]) * fs));
    const float rel = expf (-1.f / (0.001f * toReal (P_RELEASE, P[P_RELEASE]) * fs));
    const int holdS = (int) (0.001f * toReal (P_HOLD, P[P_HOLD]) * fs);
    const bool gateOn = P[P_GATE] > 0.5f, dnOn = P[P_DN] > 0.5f, listen = P[P_LISTEN] > 0.5f;
    const float dnAmt = dnOn ? toReal (P_DENOISE, P[P_DENOISE]) * 0.01f : 0.f;
    const float outG = powf (10.f, toReal (P_OUT, P[P_OUT]) / 20.f);
    const float cut = toReal (P_HPF, P[P_HPF]);
#if defined(__SSE__)
    _mm_setcsr (_mm_getcsr() | 0x8040);
#endif
    pl->hp[0].set (fs, cut); pl->hp[1].set (fs, cut);
    // keep per-channel filter state, only coefficients change
    float peak = 0, minG = 1;

    for (int i = 0; i < frames; ++i)
    {
        float x[2] = { in[0][i], in[1][i] }, det = 0;
        for (int c = 0; c < 2; ++c) if (!(fabsf (x[c]) < 1e6f)) x[c] = 0.f;   // NaN/inf guard
        for (int c = 0; c < 2; ++c) { x[c] = pl->hp[c].run (x[c]); det = std::max (det, fabsf (x[c])); }
        peak = std::max (peak, det);
        pl->smEnv = std::max (det, pl->smEnv * 0.9995f);
        float dB = 20.f * log10f (pl->smEnv + 1e-6f);
        if (dB > thr) { pl->open = true; pl->holdCnt = holdS; }
        else if (dB < thr - 3.f) { if (pl->holdCnt > 0) --pl->holdCnt; else pl->open = false; }
        float target = (!gateOn || pl->open) ? 1.f : rng;
        float k = target > pl->gain ? atk : rel;
        pl->gain = target + k * (pl->gain - target);
        minG = std::min (minG, pl->gain);

        for (int c = 0; c < 2; ++c)
        {
            float dry;
            float y = pl->dn[c].process (x[c], dnAmt, dry) * pl->gain;
            float o = (listen ? dry - y : y) * outG;
            out[c][i] = (fabsf (o) < 1e6f) ? o : 0.f;
        }
    }
    pl->inLevel = peak; pl->gateGain = minG;
}

static void processLegacy (AEffect* e, float** in, float** out, int32_t n) { processReplacing (e, in, out, n); }

//============================================================ GUI (Win32 GDI)
static const COLORREF C_BG = RGB (21, 10, 38), C_PANEL = RGB (34, 16, 61), C_PINK = RGB (255, 45, 143),
                      C_LIME = RGB (198, 255, 0), C_TEAL = RGB (29, 233, 198), C_PURP = RGB (155, 48, 217),
                      C_DIM = RGB (74, 42, 120), C_KNOB = RGB (34, 34, 34);
static const int W = 700, H = 620;
static HINSTANCE g_inst;
static const char* CLS = "ClxpsNoiseGateWnd";

static RECT knobRect (int i) { int cw = (W - 70) / 4, col = i % 4, row = i / 4; int x = 35 + col * cw, y = 235 + row * 150;
                               RECT r = { x, y, x + cw, y + 140 }; return r; }
static RECT btnRect (int j) { int bw = (W - 60) / 3; RECT r = { 30 + j * bw, 540, 30 + j * bw + bw - 10, 584 }; return r; }

static void fmtValue (Plugin* pl, int i, char* s)
{
    float v = toReal (i, pl->p[i]);
    if (i == P_HOLD || i == P_RELEASE || i == P_DENOISE || i == P_HPF) snprintf (s, 32, "%.0f %s", v, PI[i].unit);
    else snprintf (s, 32, "%.1f %s", v, PI[i].unit);
}

static HFONT mkFont (int h, const char* face) { return CreateFontA (-h, 0, 0, 0, FW_BOLD, 0, 0, 0, DEFAULT_CHARSET, 0, 0, ANTIALIASED_QUALITY, 0, face); }

static void arcPoly (HDC dc, int cx, int cy, int r, float a0, float a1, COLORREF col, int w)
{
    HPEN pen = CreatePen (PS_SOLID, w, col); HGDIOBJ old = SelectObject (dc, pen);
    int steps = std::max (2, (int) (fabsf (a1 - a0) * 20));
    for (int s = 0; s <= steps; ++s)
    {
        float a = a0 + (a1 - a0) * s / steps;
        int x = cx + (int) lroundf (sinf (a) * r), y = cy - (int) lroundf (cosf (a) * r);
        if (s == 0) MoveToEx (dc, x, y, 0); else LineTo (dc, x, y);
    }
    SelectObject (dc, old); DeleteObject (pen);
}

static void text (HDC dc, const char* s, RECT r, COLORREF c, UINT fl) { SetTextColor (dc, c); DrawTextA (dc, s, -1, &r, fl | DT_SINGLELINE); }

static void paint (HWND h, Plugin* pl)
{
    PAINTSTRUCT ps; HDC wdc = BeginPaint (h, &ps);
    HDC dc = CreateCompatibleDC (wdc); HBITMAP bm = CreateCompatibleBitmap (wdc, W, H); HGDIOBJ ob = SelectObject (dc, bm);
    SetBkMode (dc, TRANSPARENT);
    HBRUSH b = CreateSolidBrush (C_BG); RECT all = { 0, 0, W, H }; FillRect (dc, &all, b); DeleteObject (b);

    auto rrect = [&] (RECT r, COLORREF fill, COLORREF line, int lw, int rad) {
        HBRUSH fb = fill == (COLORREF) -1 ? (HBRUSH) GetStockObject (NULL_BRUSH) : CreateSolidBrush (fill);
        HPEN pn = CreatePen (PS_SOLID, lw, line);
        HGDIOBJ o1 = SelectObject (dc, fb), o2 = SelectObject (dc, pn);
        RoundRect (dc, r.left, r.top, r.right, r.bottom, rad, rad);
        SelectObject (dc, o1); SelectObject (dc, o2); DeleteObject (pn); if (fill != (COLORREF) -1) DeleteObject (fb);
    };
    rrect ({ 10, 10, W - 10, H - 10 }, -1, C_TEAL, 2, 30);

    HFONT big = mkFont (38, "Segoe UI Black"), mid = mkFont (16, "Segoe UI"), mono = mkFont (15, "Consolas");
    SelectObject (dc, big);
    text (dc, "CLXPS NOISE GATE", { 3, 22, W + 3, 74 }, C_LIME, DT_CENTER);
    text (dc, "CLXPS NOISE GATE", { 0, 20, W, 72 }, C_PINK, DT_CENTER);

    // activity meter
    rrect ({ 30, 85, W - 30, 205 }, RGB (8, 4, 16), C_TEAL, 2, 16);
    SelectObject (dc, mono); text (dc, "GATE ACTIVITY", { 42, 90, 300, 110 }, C_LIME, DT_LEFT);
    float inDb = 20.f * log10f (pl->inLevel + 1e-6f);
    float lvl = std::min (1.f, std::max (0.f, (inDb + 80.f) / 80.f));
    bool openNow = pl->gateGain > 0.5f;
    const int nb = 40; float bw = (W - 60 - 40) / (float) nb;
    for (int i = 0; i < nb; ++i)
    {
        float t = (float) i / (nb - 1);
        int hgt = 8 + (int) (60.f * (1.f - fabsf (t - 0.5f) * 2.f));
        bool lit = t <= lvl;
        COLORREF col = lit ? (openNow ? C_LIME : C_PINK) : RGB (90, 20, 60);
        HBRUSH fb = CreateSolidBrush (col);
        RECT r = { 50 + (int) (i * bw), 190 - hgt, 50 + (int) (i * bw + bw - 3), 190 };
        FillRect (dc, &r, fb); DeleteObject (fb);
    }

    // knob panel
    rrect ({ 25, 220, W - 25, 530 }, C_PANEL, C_DIM, 2, 28);
    for (int i = 0; i < 8; ++i)
    {
        RECT kr = knobRect (i); int cx = (kr.left + kr.right) / 2, cy = kr.top + 55, r = 38;
        const float start = -2.356f, end = 2.356f;  // radians from straight up
        float ang = start + (end - start) * pl->p[i];
        arcPoly (dc, cx, cy, r, start, end, C_DIM, 6);
        if (pl->p[i] > 0.001f) arcPoly (dc, cx, cy, r, start, ang, C_PURP, 6);
        HBRUSH kb = CreateSolidBrush (C_KNOB); HPEN kp = CreatePen (PS_SOLID, 1, RGB (0, 0, 0));
        HGDIOBJ o1 = SelectObject (dc, kb), o2 = SelectObject (dc, kp);
        Ellipse (dc, cx - 29, cy - 29, cx + 29, cy + 29);
        SelectObject (dc, o1); SelectObject (dc, o2); DeleteObject (kb); DeleteObject (kp);
        HPEN lp = CreatePen (PS_SOLID, 3, C_LIME); HGDIOBJ o3 = SelectObject (dc, lp);
        MoveToEx (dc, cx + (int) (sinf (ang) * 8), cy - (int) (cosf (ang) * 8), 0);
        LineTo (dc, cx + (int) (sinf (ang) * 25), cy - (int) (cosf (ang) * 25));
        SelectObject (dc, o3); DeleteObject (lp);

        SelectObject (dc, mid);
        text (dc, PI[i].name, { kr.left, cy + 46, kr.right, cy + 66 }, RGB (255, 255, 255), DT_CENTER);
        char buf[32]; fmtValue (pl, i, buf);
        RECT vr = { cx - 45, cy + 68, cx + 45, cy + 90 };
        rrect (vr, C_BG, C_TEAL, 1, 8);
        SelectObject (dc, mono); text (dc, buf, vr, C_LIME, DT_CENTER | DT_VCENTER);
    }

    // toggles
    for (int j = 0; j < 3; ++j)
    {
        RECT r = btnRect (j); bool on = pl->p[P_GATE + j] > 0.5f;
        rrect (r, on ? RGB (70, 14, 48) : C_BG, C_PINK, 3, 16);
        char buf[48]; snprintf (buf, 48, "%s: %s", PI[P_GATE + j].name, on ? "ON" : "OFF");
        SelectObject (dc, mono); text (dc, buf, r, C_LIME, DT_CENTER | DT_VCENTER);
    }
    SelectObject (dc, mid);
    text (dc, "Made by Clxp", { 0, H - 34, W, H - 14 }, C_LIME, DT_CENTER);

    DeleteObject (big); DeleteObject (mid); DeleteObject (mono);
    BitBlt (wdc, 0, 0, W, H, dc, 0, 0, SRCCOPY);
    SelectObject (dc, ob); DeleteObject (bm); DeleteDC (dc);
    EndPaint (h, &ps);
}

static int g_drag = -1, g_dragY = 0; static float g_dragStart = 0;

static void notify (Plugin* pl, int i)
{
    if (pl->master) pl->master (&pl->eff, audioMasterAutomate, i, 0, 0, pl->p[i]);
}

static LRESULT CALLBACK wndProc (HWND h, UINT m, WPARAM w, LPARAM l)
{
    Plugin* pl = (Plugin*) GetWindowLongPtrA (h, GWLP_USERDATA);
    switch (m)
    {
        case WM_CREATE: SetTimer (h, 1, 33, 0); return 0;
        case WM_TIMER: InvalidateRect (h, 0, FALSE); return 0;
        case WM_ERASEBKGND: return 1;
        case WM_PAINT: if (pl) paint (h, pl); else { PAINTSTRUCT ps; BeginPaint (h, &ps); EndPaint (h, &ps); } return 0;
        case WM_LBUTTONDOWN:
        case WM_LBUTTONDBLCLK:
        {
            if (!pl) break;
            POINT pt = { (short) LOWORD (l), (short) HIWORD (l) };
            for (int i = 0; i < 8; ++i)
            {
                RECT r = knobRect (i); r.bottom = r.top + 140;
                if (PtInRect (&r, pt))
                {
                    if (m == WM_LBUTTONDBLCLK) { setParam (pl, i, toNorm (i, PI[i].def)); notify (pl, i); }
                    else { g_drag = i; g_dragY = pt.y; g_dragStart = pl->p[i]; SetCapture (h); }
                    return 0;
                }
            }
            for (int j = 0; j < 3; ++j)
            {
                RECT r = btnRect (j);
                if (PtInRect (&r, pt)) { int i = P_GATE + j; setParam (pl, i, pl->p[i] > 0.5f ? 0.f : 1.f); notify (pl, i); return 0; }
            }
            break;
        }
        case WM_MOUSEMOVE:
            if (pl && g_drag >= 0 && (w & MK_LBUTTON))
            {
                float fine = (w & MK_SHIFT) ? 0.1f : 1.f;
                int dy = g_dragY - (short) HIWORD (l);
                setParam (pl, g_drag, g_dragStart + dy * 0.006f * fine);
                notify (pl, g_drag);
            }
            return 0;
        case WM_LBUTTONUP: g_drag = -1; ReleaseCapture(); return 0;
        case WM_DESTROY: KillTimer (h, 1); return 0;
    }
    return DefWindowProcA (h, m, w, l);
}

//============================================================ VST2 dispatcher
static ERect g_rect = { 0, 0, (int16_t) H, (int16_t) W };
static char g_chunk[sizeof (float) * P_COUNT];

static void copyStr (void* dst, const char* s, size_t max = 64) { strncpy ((char*) dst, s, max - 1); ((char*) dst)[max - 1] = 0; }

static intptr_t dispatcher (AEffect* e, int32_t op, int32_t idx, intptr_t val, void* ptr, float opt)
{
    Plugin* pl = (Plugin*) e->object;
    switch (op)
    {
        case effClose: if (pl->hwnd) DestroyWindow (pl->hwnd); delete pl; return 0;
        case effGetProgram: return 0;
        case effSetProgramName: strncpy (pl->programName, (char*) ptr, 31); return 0;
        case effGetProgramName: copyStr (ptr, pl->programName, 24); return 0;
        case effGetParamLabel: if (idx < P_COUNT) copyStr (ptr, PI[idx].unit, 8); return 0;
        case effGetParamDisplay: if (idx < P_COUNT) { char b[32]; if (idx >= P_GATE) snprintf (b, 32, "%s", pl->p[idx] > 0.5f ? "ON" : "OFF"); else snprintf (b, 32, "%.1f", toReal (idx, pl->p[idx])); copyStr (ptr, b, 8); } return 0;
        case effGetParamName: if (idx < P_COUNT) copyStr (ptr, PI[idx].name, 8); return 0;
        case effSetSampleRate: pl->fs = opt; return 0;
        case effMainsChanged:
            if (val) { for (int c = 0; c < 2; ++c) { pl->dn[c].reset(); pl->hp[c] = HPF(); } pl->gain = 1; pl->smEnv = 0; pl->holdCnt = 0; pl->open = false; }
            return 0;
        case effEditGetRect: *(ERect**) ptr = &g_rect; return 1;
        case effEditOpen:
        {
            WNDCLASSA wc = {}; wc.style = CS_DBLCLKS; wc.lpfnWndProc = wndProc; wc.hInstance = g_inst;
            wc.hCursor = LoadCursor (0, IDC_ARROW); wc.lpszClassName = CLS;
            RegisterClassA (&wc);
            pl->hwnd = CreateWindowExA (0, CLS, "Clxps Noise Gate", WS_CHILD | WS_VISIBLE, 0, 0, W, H, (HWND) ptr, 0, g_inst, 0);
            SetWindowLongPtrA (pl->hwnd, GWLP_USERDATA, (LONG_PTR) pl);
            return 1;
        }
        case effEditClose: if (pl->hwnd) { DestroyWindow (pl->hwnd); pl->hwnd = nullptr; } return 0;
        case effGetChunk:
            memcpy (g_chunk, pl->p, sizeof g_chunk); *(void**) ptr = g_chunk; return sizeof g_chunk;
        case effSetChunk:
            if (val == (intptr_t) sizeof g_chunk) memcpy (pl->p, ptr, sizeof g_chunk); return 0;
        case effGetEffectName: case effGetProductString: copyStr (ptr, "Clxps Noise Gate"); return 1;
        case effGetVendorString: copyStr (ptr, "Clxp"); return 1;
        case effGetVendorVersion: return 1000;
        case effGetVstVersion: return 2400;
        case effCanDo: return (!strcmp ((char*) ptr, "receiveVstEvents") ? 0 : 0);
    }
    return 0;
}

static void setParameterCb (AEffect* e, int32_t i, float v) { if (i >= 0 && i < P_COUNT) setParam ((Plugin*) e->object, i, v); }
static float getParameterCb (AEffect* e, int32_t i) { return (i >= 0 && i < P_COUNT) ? ((Plugin*) e->object)->p[i] : 0.f; }

extern "C" __declspec (dllexport) AEffect* VSTPluginMain (AudioMasterCb master)
{
    Plugin* pl = new Plugin();
    pl->master = master;
    for (int i = 0; i < P_COUNT; ++i) pl->p[i] = toNorm (i, PI[i].def);
    AEffect& e = pl->eff;
    memset (&e, 0, sizeof e);
    e.magic = makeMagic();
    e.dispatcher = dispatcher; e.process = processLegacy;
    e.setParameter = setParameterCb; e.getParameter = getParameterCb;
    e.numPrograms = 1; e.numParams = P_COUNT; e.numInputs = 2; e.numOutputs = 2;
    e.flags = effFlagsHasEditor | effFlagsCanReplacing | effFlagsProgramChunks;
    e.initialDelay = FN - 1;
    e.uniqueID = ('C' << 24) | ('x' << 16) | ('N' << 8) | 'G';
    e.version = 1000;
    e.processReplacing = processReplacing;
    e.object = pl;
    return &e;
}

BOOL WINAPI DllMain (HINSTANCE h, DWORD reason, LPVOID) { if (reason == DLL_PROCESS_ATTACH) g_inst = h; return TRUE; }
