# Test-media generator for the voice isolator's audio loader (Windows PowerShell 5.1,
# no third-party tools, no input files). Synthesizes a speech-like signal and writes:
#   src-48k-mono.wav, src-44k-stereo.wav        16-bit PCM sources (the references)
#   pcm-44k-stereo.aiff, pcm-44k-stereo.caf      written by hand
#   aac-lc-48k-mono.m4a, aac-lc-44k-stereo.m4a  AAC-LC in MP4      (WinRT MediaTranscoder)
#   alac-44k-stereo.m4a                          ALAC in MP4        (WinRT MediaTranscoder)
#   he-aac-44k-stereo.m4a                        HE-AAC v1 in MP4   (WinRT MediaTranscoder + MF profile attribute)
#   aac-lc-48k-mono.aac                          raw ADTS AAC       (WinRT MediaTranscoder, ADTS container)
#   video-first-aac.mp4                          H.264 track 1, AAC-LC track 2 (Media Foundation Sink Writer)
#   video-first-he-aac.mp4                       H.264 track 1, HE-AAC v1 track 2
#   video-first-aac-5.1.mp4                      H.264 track 1, 6-channel AAC-LC track 2
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File gen-media.ps1 -OutDir <folder>
param(
    [Parameter(Mandatory = $true)][string]$OutDir,
    [double]$Seconds = 4.0
)
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force $OutDir | Out-Null
$OutDir = (Resolve-Path $OutDir).Path

$cs = @'
using System;
using System.Runtime.InteropServices;

// Writes an MP4 whose first stream is H.264 video (a solid colour) and whose second
// stream is AAC audio, through the Media Foundation Sink Writer that ships with Windows.
public static class MfVideoAudio
{
    [DllImport("mfplat.dll", ExactSpelling = true)] static extern int MFStartup(int version, int flags);
    [DllImport("mfplat.dll", ExactSpelling = true)] static extern int MFShutdown();
    [DllImport("mfplat.dll", ExactSpelling = true)] static extern int MFCreateMediaType(out IntPtr type);
    [DllImport("mfplat.dll", ExactSpelling = true)] static extern int MFCreateSample(out IntPtr sample);
    [DllImport("mfplat.dll", ExactSpelling = true)] static extern int MFCreateMemoryBuffer(int max, out IntPtr buffer);
    [DllImport("mfplat.dll", ExactSpelling = true)] static extern int MFCreateAttributes(out IntPtr attrs, int size);
    [DllImport("mfreadwrite.dll", ExactSpelling = true, CharSet = CharSet.Unicode)]
    static extern int MFCreateSinkWriterFromURL(string url, IntPtr byteStream, IntPtr attrs, out IntPtr writer);

    // IMFAttributes: only the setters are called; the other slots keep the vtable order.
    [ComImport, Guid("2cd2d921-c447-44a7-a13c-4adabfc247e3"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IMFAttributes
    {
        void GetItem(); void GetItemType(); void CompareItem(); void Compare();
        void GetUINT32(); void GetUINT64(); void GetDouble(); void GetGUID();
        void GetStringLength(); void GetString(); void GetAllocatedString();
        void GetBlobSize(); void GetBlob(); void GetAllocatedBlob(); void GetUnknown();
        void SetItem(); void DeleteItem(); void DeleteAllItems();
        [PreserveSig] int SetUINT32([In] ref Guid key, int value);
        [PreserveSig] int SetUINT64([In] ref Guid key, long value);
        void SetDouble();
        [PreserveSig] int SetGUID([In] ref Guid key, [In] ref Guid value);
        void SetString(); void SetBlob(); void SetUnknown(); void LockStore(); void UnlockStore();
        void GetCount(); void GetItemByIndex(); void CopyAllItems();
    }

    [ComImport, Guid("c40a00f2-b93a-4d80-ae8c-5a1c634f58e4"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IMFSample
    {
        void GetItem(); void GetItemType(); void CompareItem(); void Compare();
        void GetUINT32(); void GetUINT64(); void GetDouble(); void GetGUID();
        void GetStringLength(); void GetString(); void GetAllocatedString();
        void GetBlobSize(); void GetBlob(); void GetAllocatedBlob(); void GetUnknown();
        void SetItem(); void DeleteItem(); void DeleteAllItems();
        void SetUINT32(); void SetUINT64(); void SetDouble(); void SetGUID();
        void SetString(); void SetBlob(); void SetUnknown(); void LockStore(); void UnlockStore();
        void GetCount(); void GetItemByIndex(); void CopyAllItems();
        void GetSampleFlags(); void SetSampleFlags();
        void GetSampleTime();
        [PreserveSig] int SetSampleTime(long time);
        void GetSampleDuration();
        [PreserveSig] int SetSampleDuration(long duration);
        void GetBufferCount(); void GetBufferByIndex(); void ConvertToContiguousBuffer();
        [PreserveSig] int AddBuffer(IntPtr buffer);
    }

    [ComImport, Guid("045FA593-8799-42b8-BC8D-8968C6453507"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IMFMediaBuffer
    {
        [PreserveSig] int Lock(out IntPtr data, out int max, out int current);
        [PreserveSig] int Unlock();
        void GetCurrentLength();
        [PreserveSig] int SetCurrentLength(int length);
    }

    [ComImport, Guid("3137f1cd-fe5e-4805-a5d8-fb477448cb3d"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IMFSinkWriter
    {
        [PreserveSig] int AddStream(IntPtr targetType, out int index);
        [PreserveSig] int SetInputMediaType(int index, IntPtr inputType, IntPtr encodingParameters);
        [PreserveSig] int BeginWriting();
        [PreserveSig] int WriteSample(int index, IntPtr sample);
        void SendStreamTick(); void PlaceMarker(); void NotifyEndOfSegment(); void Flush();
        [PreserveSig] int Finalize_();
    }

    static readonly Guid MF_MT_MAJOR_TYPE = new Guid("48eba18e-f8c9-4687-bf11-0a74c9f96a8f");
    static readonly Guid MF_MT_SUBTYPE = new Guid("f7e34c9a-42e8-4714-b74b-cb29d72c35e5");
    static readonly Guid MF_MT_AVG_BITRATE = new Guid("20332624-fb0d-4d9e-bd0d-cbf6786c102e");
    static readonly Guid MF_MT_INTERLACE_MODE = new Guid("e2724bb8-e676-4806-b4b2-a8d6efb44ccd");
    static readonly Guid MF_MT_FRAME_SIZE = new Guid("1652c33d-d6b2-4012-b834-72030849a37d");
    static readonly Guid MF_MT_FRAME_RATE = new Guid("c459a2e8-3d2c-4e44-b132-fee5156c7bb0");
    static readonly Guid MF_MT_PIXEL_ASPECT_RATIO = new Guid("c6376a1e-8d0a-4027-be45-6d9a0ad39bb6");
    static readonly Guid MF_MT_DEFAULT_STRIDE = new Guid("644b4e48-1e02-4516-b0eb-c01ca9d49ac6");
    static readonly Guid MF_MT_AUDIO_NUM_CHANNELS = new Guid("37e48bf5-645e-4c5b-89de-ada9e29b696a");
    static readonly Guid MF_MT_AUDIO_SAMPLES_PER_SECOND = new Guid("5faeeae7-0290-4c31-9e8a-c534f68d9dba");
    static readonly Guid MF_MT_AUDIO_BITS_PER_SAMPLE = new Guid("f2deb57f-40fa-4764-aa33-ed4f2d1ff669");
    static readonly Guid MF_MT_AUDIO_BLOCK_ALIGNMENT = new Guid("322de230-9eeb-43bd-ab7a-ff412251541d");
    static readonly Guid MF_MT_AUDIO_AVG_BYTES_PER_SECOND = new Guid("1aab75c8-cfef-451c-ab95-ac034b8e1731");
    static readonly Guid MF_MT_AUDIO_CHANNEL_MASK = new Guid("55fb5765-644a-4caf-8479-938983bb1588");
    static readonly Guid MF_MT_AAC_AUDIO_PROFILE_LEVEL_INDICATION = new Guid("7632f0e6-9538-4d61-acda-ea29c8c14456");
    static readonly Guid MF_TRANSCODE_CONTAINERTYPE = new Guid("150ff23f-4abc-478b-ac4f-e1916fba1cca");
    static readonly Guid MFTranscodeContainerType_MPEG4 = new Guid("dc6cd05d-b9d0-40ef-bd35-fa622c1ab28a");
    static readonly Guid MFMediaType_Video = new Guid("73646976-0000-0010-8000-00AA00389B71");
    static readonly Guid MFMediaType_Audio = new Guid("73647561-0000-0010-8000-00AA00389B71");
    static readonly Guid MFVideoFormat_H264 = new Guid("34363248-0000-0010-8000-00AA00389B71");
    static readonly Guid MFVideoFormat_RGB32 = new Guid("00000016-0000-0010-8000-00AA00389B71");
    static readonly Guid MFAudioFormat_AAC = new Guid("00001610-0000-0010-8000-00AA00389B71");
    static readonly Guid MFAudioFormat_PCM = new Guid("00000001-0000-0010-8000-00AA00389B71");

    static void Check(int hr, string what)
    {
        if (hr < 0) throw new COMException(what + " failed", hr);
    }

    static IMFAttributes NewType(out IntPtr raw)
    {
        Check(MFCreateMediaType(out raw), "MFCreateMediaType");
        return (IMFAttributes)Marshal.GetObjectForIUnknown(raw);
    }

    static void SetU32(IMFAttributes a, Guid k, int v) { Check(a.SetUINT32(ref k, v), "SetUINT32"); }
    static void SetU64(IMFAttributes a, Guid k, long v) { Check(a.SetUINT64(ref k, v), "SetUINT64"); }
    static void SetGuid(IMFAttributes a, Guid k, Guid v) { Check(a.SetGUID(ref k, ref v), "SetGUID"); }
    static long Pack(int hi, int lo) { return ((long)hi << 32) | (uint)lo; }

    static void WriteBytes(IMFSinkWriter w, int stream, byte[] data, long time, long duration)
    {
        IntPtr bufRaw, sampleRaw;
        Check(MFCreateMemoryBuffer(data.Length, out bufRaw), "MFCreateMemoryBuffer");
        var buf = (IMFMediaBuffer)Marshal.GetObjectForIUnknown(bufRaw);
        IntPtr p; int max, cur;
        Check(buf.Lock(out p, out max, out cur), "Lock");
        Marshal.Copy(data, 0, p, data.Length);
        Check(buf.Unlock(), "Unlock");
        Check(buf.SetCurrentLength(data.Length), "SetCurrentLength");
        Check(MFCreateSample(out sampleRaw), "MFCreateSample");
        var sample = (IMFSample)Marshal.GetObjectForIUnknown(sampleRaw);
        Check(sample.AddBuffer(bufRaw), "AddBuffer");
        Check(sample.SetSampleTime(time), "SetSampleTime");
        Check(sample.SetSampleDuration(duration), "SetSampleDuration");
        Check(w.WriteSample(stream, sampleRaw), "WriteSample");
        Marshal.ReleaseComObject(sample); Marshal.Release(sampleRaw);
        Marshal.ReleaseComObject(buf); Marshal.Release(bufRaw);
    }

    /// pcm: interleaved 16-bit samples. aacProfile: 0x29 = AAC-LC, 0x2C = HE-AAC.
    public static void Write(string path, short[] pcm, int rate, int channels, int aacBytesPerSecond, int aacProfile)
    {
        const int W = 320, H = 240, FPS = 25;
        Check(MFStartup(0x00020070, 0), "MFStartup");
        try
        {
            IntPtr attrsRaw;
            Check(MFCreateAttributes(out attrsRaw, 1), "MFCreateAttributes");
            var attrs = (IMFAttributes)Marshal.GetObjectForIUnknown(attrsRaw);
            SetGuid(attrs, MF_TRANSCODE_CONTAINERTYPE, MFTranscodeContainerType_MPEG4);
            IntPtr writerRaw;
            Check(MFCreateSinkWriterFromURL(path, IntPtr.Zero, attrsRaw, out writerRaw), "MFCreateSinkWriterFromURL");
            var w = (IMFSinkWriter)Marshal.GetObjectForIUnknown(writerRaw);

            // stream 0: H.264 video
            IntPtr vOutRaw, vInRaw, aOutRaw, aInRaw;
            var vOut = NewType(out vOutRaw);
            SetGuid(vOut, MF_MT_MAJOR_TYPE, MFMediaType_Video);
            SetGuid(vOut, MF_MT_SUBTYPE, MFVideoFormat_H264);
            SetU32(vOut, MF_MT_AVG_BITRATE, 200000);
            SetU32(vOut, MF_MT_INTERLACE_MODE, 2);
            SetU64(vOut, MF_MT_FRAME_SIZE, Pack(W, H));
            SetU64(vOut, MF_MT_FRAME_RATE, Pack(FPS, 1));
            SetU64(vOut, MF_MT_PIXEL_ASPECT_RATIO, Pack(1, 1));
            int vIndex;
            Check(w.AddStream(vOutRaw, out vIndex), "AddStream video");
            var vIn = NewType(out vInRaw);
            SetGuid(vIn, MF_MT_MAJOR_TYPE, MFMediaType_Video);
            SetGuid(vIn, MF_MT_SUBTYPE, MFVideoFormat_RGB32);
            SetU32(vIn, MF_MT_INTERLACE_MODE, 2);
            SetU64(vIn, MF_MT_FRAME_SIZE, Pack(W, H));
            SetU64(vIn, MF_MT_FRAME_RATE, Pack(FPS, 1));
            SetU64(vIn, MF_MT_PIXEL_ASPECT_RATIO, Pack(1, 1));
            SetU32(vIn, MF_MT_DEFAULT_STRIDE, W * 4);
            Check(w.SetInputMediaType(vIndex, vInRaw, IntPtr.Zero), "SetInputMediaType video");

            // stream 1: AAC audio
            var aOut = NewType(out aOutRaw);
            SetGuid(aOut, MF_MT_MAJOR_TYPE, MFMediaType_Audio);
            SetGuid(aOut, MF_MT_SUBTYPE, MFAudioFormat_AAC);
            SetU32(aOut, MF_MT_AUDIO_BITS_PER_SAMPLE, 16);
            SetU32(aOut, MF_MT_AUDIO_SAMPLES_PER_SECOND, rate);
            SetU32(aOut, MF_MT_AUDIO_NUM_CHANNELS, channels);
            SetU32(aOut, MF_MT_AUDIO_AVG_BYTES_PER_SECOND, aacBytesPerSecond);
            SetU32(aOut, MF_MT_AAC_AUDIO_PROFILE_LEVEL_INDICATION, aacProfile);
            int aIndex;
            Check(w.AddStream(aOutRaw, out aIndex), "AddStream audio");
            var aIn = NewType(out aInRaw);
            SetGuid(aIn, MF_MT_MAJOR_TYPE, MFMediaType_Audio);
            SetGuid(aIn, MF_MT_SUBTYPE, MFAudioFormat_PCM);
            SetU32(aIn, MF_MT_AUDIO_BITS_PER_SAMPLE, 16);
            SetU32(aIn, MF_MT_AUDIO_SAMPLES_PER_SECOND, rate);
            SetU32(aIn, MF_MT_AUDIO_NUM_CHANNELS, channels);
            SetU32(aIn, MF_MT_AUDIO_BLOCK_ALIGNMENT, 2 * channels);
            SetU32(aIn, MF_MT_AUDIO_AVG_BYTES_PER_SECOND, 2 * channels * rate);
            if (channels == 6) SetU32(aIn, MF_MT_AUDIO_CHANNEL_MASK, 0x3F);
            Check(w.SetInputMediaType(aIndex, aInRaw, IntPtr.Zero), "SetInputMediaType audio");

            Check(w.BeginWriting(), "BeginWriting");
            long frames = pcm.Length / channels;
            long total = frames * 10000000L / rate;           // 100 ns units
            long frameDur = 10000000L / FPS;
            byte[] pixels = new byte[W * H * 4];
            long chunk = rate / 10;                            // 100 ms of audio per sample
            long vt = 0, af = 0;
            while (vt < total || af < frames)
            {
                long at = af * 10000000L / rate;
                if (vt < total && (af >= frames || vt <= at))
                {
                    int k = (int)(vt / frameDur);
                    for (int i = 0; i < pixels.Length; i += 4)
                    {
                        pixels[i] = (byte)(160 + k % 60); pixels[i + 1] = 90; pixels[i + 2] = 30; pixels[i + 3] = 255;
                    }
                    WriteBytes(w, vIndex, pixels, vt, frameDur);
                    vt += frameDur;
                }
                else
                {
                    long n = Math.Min(chunk, frames - af);
                    byte[] bytes = new byte[n * channels * 2];
                    Buffer.BlockCopy(pcm, (int)(af * channels * 2), bytes, 0, bytes.Length);
                    WriteBytes(w, aIndex, bytes, at, n * 10000000L / rate);
                    af += n;
                }
            }
            Check(w.Finalize_(), "Finalize");
            Marshal.ReleaseComObject(w);
        }
        finally
        {
            MFShutdown();
        }
    }
}

// A speech-like test signal: a gliding harmonic "voice" with formant-ish weights,
// a syllable envelope and a little noise; channel c is scaled by 1 - 0.2 c.
public static class TestSignal
{
    public static short[] Make(int rate, double seconds, int channels)
    {
        int n = (int)(rate * seconds);
        var data = new short[n * channels];
        var rng = new Random(1234);
        double phase = 0;
        for (int i = 0; i < n; i++)
        {
            double t = (double)i / rate;
            double f0 = 140 + 30 * Math.Sin(2 * Math.PI * 0.7 * t) + 8 * Math.Sin(2 * Math.PI * 5 * t);
            phase += 2 * Math.PI * f0 / rate;
            double v = 0;
            for (int h = 1; h <= 12; h++)
            {
                double fh = h * f0;
                double w = Math.Exp(-Math.Pow((fh - 500) / 300, 2)) + 0.6 * Math.Exp(-Math.Pow((fh - 1500) / 400, 2)) + 0.05;
                v += w * Math.Sin(h * phase) / h;
            }
            double env = Math.Pow(Math.Max(0, Math.Sin(2 * Math.PI * 2.5 * t)), 0.6);
            double s = 0.35 * env * v + 0.01 * (rng.NextDouble() * 2 - 1);
            for (int c = 0; c < channels; c++)
                data[i * channels + c] = (short)Math.Round(Math.Max(-1, Math.Min(1, s * (1 - 0.2 * c))) * 32767);
        }
        return data;
    }
}
'@
Add-Type -TypeDefinition $cs

# ---- 1. sources and hand-written containers
function Write-Wav([string]$path, [int16[]]$pcm, [int]$rate, [int]$channels) {
    $bw = New-Object System.IO.BinaryWriter ([System.IO.File]::Create($path))
    $bytes = $pcm.Length * 2
    $bw.Write([Text.Encoding]::ASCII.GetBytes('RIFF')); $bw.Write([int](36 + $bytes))
    $bw.Write([Text.Encoding]::ASCII.GetBytes('WAVEfmt ')); $bw.Write([int]16)
    $bw.Write([int16]1); $bw.Write([int16]$channels); $bw.Write([int]$rate)
    $bw.Write([int]($rate * $channels * 2)); $bw.Write([int16]($channels * 2)); $bw.Write([int16]16)
    $bw.Write([Text.Encoding]::ASCII.GetBytes('data')); $bw.Write([int]$bytes)
    $raw = New-Object byte[] $bytes; [Buffer]::BlockCopy($pcm, 0, $raw, 0, $bytes); $bw.Write($raw)
    $bw.Close()
}
function Write-BE([System.IO.BinaryWriter]$bw, [byte[]]$b) { [Array]::Reverse($b); $bw.Write($b) }
function Get-BigEndianPcm([int16[]]$pcm) {
    $raw = New-Object byte[] ($pcm.Length * 2); [Buffer]::BlockCopy($pcm, 0, $raw, 0, $raw.Length)
    for ($i = 0; $i -lt $raw.Length; $i += 2) { $t = $raw[$i]; $raw[$i] = $raw[$i + 1]; $raw[$i + 1] = $t }
    return , $raw
}

# AIFF, 16-bit big-endian PCM; the rate is an 80-bit extended float
function Write-Aiff([string]$path, [int16[]]$pcm, [int]$rate, [int]$channels) {
    $bw = New-Object System.IO.BinaryWriter ([System.IO.File]::Create($path))
    $ssnd = 8 + $pcm.Length * 2
    $bw.Write([Text.Encoding]::ASCII.GetBytes('FORM')); Write-BE $bw ([BitConverter]::GetBytes([int](4 + 8 + 18 + 8 + $ssnd)))
    $bw.Write([Text.Encoding]::ASCII.GetBytes('AIFFCOMM')); Write-BE $bw ([BitConverter]::GetBytes([int]18))
    Write-BE $bw ([BitConverter]::GetBytes([int16]$channels)); Write-BE $bw ([BitConverter]::GetBytes([int]($pcm.Length / $channels)))
    Write-BE $bw ([BitConverter]::GetBytes([int16]16))
    $e = [int][Math]::Floor([Math]::Log($rate, 2))
    Write-BE $bw ([BitConverter]::GetBytes([uint16](16383 + $e)))
    Write-BE $bw ([BitConverter]::GetBytes([uint64]([double]$rate * [Math]::Pow(2, 63 - $e))))
    $bw.Write([Text.Encoding]::ASCII.GetBytes('SSND')); Write-BE $bw ([BitConverter]::GetBytes([int]$ssnd))
    $bw.Write([int]0); $bw.Write([int]0)
    $bw.Write((Get-BigEndianPcm $pcm))
    $bw.Close()
}

# CAF, 16-bit little-endian linear PCM
function Write-Caf([string]$path, [int16[]]$pcm, [int]$rate, [int]$channels) {
    $bw = New-Object System.IO.BinaryWriter ([System.IO.File]::Create($path))
    $bw.Write([Text.Encoding]::ASCII.GetBytes('caff')); Write-BE $bw ([BitConverter]::GetBytes([uint16]1)); Write-BE $bw ([BitConverter]::GetBytes([uint16]0))
    $bw.Write([Text.Encoding]::ASCII.GetBytes('desc')); Write-BE $bw ([BitConverter]::GetBytes([int64]32))
    Write-BE $bw ([BitConverter]::GetBytes([double]$rate))
    $bw.Write([Text.Encoding]::ASCII.GetBytes('lpcm'))
    Write-BE $bw ([BitConverter]::GetBytes([uint32]2))                # flags: little endian (signed integer)
    Write-BE $bw ([BitConverter]::GetBytes([uint32](2 * $channels)))  # bytes per packet
    Write-BE $bw ([BitConverter]::GetBytes([uint32]1))                # frames per packet
    Write-BE $bw ([BitConverter]::GetBytes([uint32]$channels))
    Write-BE $bw ([BitConverter]::GetBytes([uint32]16))
    $bw.Write([Text.Encoding]::ASCII.GetBytes('data')); Write-BE $bw ([BitConverter]::GetBytes([int64](4 + $pcm.Length * 2)))
    $bw.Write([uint32]0)                                              # edit count
    $raw = New-Object byte[] ($pcm.Length * 2); [Buffer]::BlockCopy($pcm, 0, $raw, 0, $raw.Length); $bw.Write($raw)
    $bw.Close()
}

$mono = [TestSignal]::Make(48000, $Seconds, 1)
$stereo = [TestSignal]::Make(44100, $Seconds, 2)
$six = [TestSignal]::Make(48000, $Seconds, 6)
Write-Wav (Join-Path $OutDir 'src-48k-mono.wav') $mono 48000 1
Write-Wav (Join-Path $OutDir 'src-44k-stereo.wav') $stereo 44100 2
Write-Wav (Join-Path $OutDir 'src-48k-5.1.wav') $six 48000 6
Write-Aiff (Join-Path $OutDir 'pcm-44k-stereo.aiff') $stereo 44100 2
Write-Caf (Join-Path $OutDir 'pcm-44k-stereo.caf') $stereo 44100 2
Write-Host 'wrote WAV, AIFF, CAF'

# ---- 2. WinRT from PowerShell 5.1: await IAsyncOperation* through AsTask
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$ext = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 }
$asTaskOp = $ext | Where-Object { $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' } | Select-Object -First 1
$asTaskActionProgress = $ext | Where-Object { $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncActionWithProgress`1' } | Select-Object -First 1
function Await($op, [Type]$result) {
    $t = $asTaskOp.MakeGenericMethod($result).Invoke($null, @($op)); $t.Wait(-1) | Out-Null; $t.Result
}
function AwaitActionP($op, [Type]$progress) {
    $t = $asTaskActionProgress.MakeGenericMethod($progress).Invoke($null, @($op)); $t.Wait(-1) | Out-Null
}
[void][Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime]
[void][Windows.Storage.StorageFolder, Windows.Storage, ContentType = WindowsRuntime]
[void][Windows.Media.Transcoding.MediaTranscoder, Windows.Media.Transcoding, ContentType = WindowsRuntime]
[void][Windows.Media.MediaProperties.MediaEncodingProfile, Windows.Media.MediaProperties, ContentType = WindowsRuntime]
$folder = Await ([Windows.Storage.StorageFolder]::GetFolderFromPathAsync($OutDir)) ([Windows.Storage.StorageFolder])

function Convert-Audio([string]$srcName, [string]$dstName, $profile) {
    $src = Await ($folder.GetFileAsync($srcName)) ([Windows.Storage.StorageFile])
    $dst = Await ($folder.CreateFileAsync($dstName, [Windows.Storage.CreationCollisionOption]::ReplaceExisting)) ([Windows.Storage.StorageFile])
    $tc = New-Object Windows.Media.Transcoding.MediaTranscoder
    $prep = Await ($tc.PrepareFileTranscodeAsync($src, $dst, $profile)) ([Windows.Media.Transcoding.PrepareTranscodeResult])
    if (-not $prep.CanTranscode) { throw "cannot transcode to ${dstName}: $($prep.FailureReason)" }
    AwaitActionP ($prep.TranscodeAsync()) ([double])
    Write-Host "wrote $dstName"
}
# the presets carry their own rate and channel count (CreateAlac(High) is 48 kHz): set them
function Set-Format($profile, [int]$rate, [int]$channels, [int]$bitrate) {
    $profile.Audio.SampleRate = $rate; $profile.Audio.ChannelCount = $channels
    if ($bitrate) { $profile.Audio.Bitrate = $bitrate }
    $profile
}
$Q = [Windows.Media.MediaProperties.AudioEncodingQuality]
$MEP = [Windows.Media.MediaProperties.MediaEncodingProfile]

Convert-Audio 'src-48k-mono.wav' 'aac-lc-48k-mono.m4a' (Set-Format ($MEP::CreateM4a($Q::High)) 48000 1 128000)
Convert-Audio 'src-44k-stereo.wav' 'aac-lc-44k-stereo.m4a' (Set-Format ($MEP::CreateM4a($Q::High)) 44100 2 128000)
$alac = Set-Format ($MEP::CreateAlac($Q::High)) 44100 2 0
$alac.Audio.BitsPerSample = 16
Convert-Audio 'src-44k-stereo.wav' 'alac-44k-stereo.m4a' $alac

# HE-AAC v1: MF_MT_AAC_AUDIO_PROFILE_LEVEL_INDICATION = 0x2C (HE-AAC level 2) on the audio properties.
# PowerShell 5.1 does not see the projected IDictionary methods of WinRT objects: call Add by reflection.
$he = Set-Format ($MEP::CreateM4a($Q::Low)) 44100 2 64000
[System.Collections.Generic.IDictionary[Guid, Object]].GetMethod('Add', [Type[]]@([Guid], [Object])).Invoke(
    $he.Audio.Properties, @([Guid]'7632f0e6-9538-4d61-acda-ea29c8c14456', [uint32]0x2C)) | Out-Null
Convert-Audio 'src-44k-stereo.wav' 'he-aac-44k-stereo.m4a' $he

# raw ADTS AAC (.aac)
$adts = New-Object Windows.Media.MediaProperties.MediaEncodingProfile
$adts.Audio = [Windows.Media.MediaProperties.AudioEncodingProperties]::CreateAacAdts(48000, 1, 128000)
$adts.Container = New-Object Windows.Media.MediaProperties.ContainerEncodingProperties
$adts.Container.Subtype = 'ADTS'
Convert-Audio 'src-48k-mono.wav' 'aac-lc-48k-mono.aac' $adts

# ---- 3. MP4 files whose first track is video (Media Foundation Sink Writer, see the C# above).
# (Windows.Media.Editing.MediaComposition.RenderToFileAsync hangs from a desktop PowerShell.)
# AAC bitrate is given in bytes per second: 12000, 16000, 20000 or 24000 per channel set.
[MfVideoAudio]::Write((Join-Path $OutDir 'video-first-aac.mp4'), $mono, 48000, 1, 16000, 0x29)
Write-Host 'wrote video-first-aac.mp4'
[MfVideoAudio]::Write((Join-Path $OutDir 'video-first-he-aac.mp4'), $stereo, 44100, 2, 8000, 0x2C)
Write-Host 'wrote video-first-he-aac.mp4'
try {
    [MfVideoAudio]::Write((Join-Path $OutDir 'video-first-aac-5.1.mp4'), $six, 48000, 6, 24000, 0x2A)   # 5.1 needs AAC level 4 (0x2A)
    Write-Host 'wrote video-first-aac-5.1.mp4'
} catch { Write-Host "5.1 AAC: $($_.Exception.Message)" }

# ---- 4. the same ADTS stream with the MPEG-2 ID bit set in every header (sync FFF9 instead of FFF1)
$b = [IO.File]::ReadAllBytes((Join-Path $OutDir 'aac-lc-48k-mono.aac'))
$i = 0
while ($i + 7 -le $b.Length -and $b[$i] -eq 0xFF -and ($b[$i + 1] -band 0xF6) -eq 0xF0) {
    $b[$i + 1] = $b[$i + 1] -bor 0x08
    $i += (([int]($b[$i + 3] -band 3)) -shl 11) -bor ([int]$b[$i + 4] -shl 3) -bor ([int]$b[$i + 5] -shr 5)
}
[IO.File]::WriteAllBytes((Join-Path $OutDir 'aac-lc-48k-mono-mpeg2.aac'), $b)
Write-Host "wrote aac-lc-48k-mono-mpeg2.aac ($i of $($b.Length) bytes walked)"

# ---- 5. MP3 and FLAC (formats the loader already reads: regression checks)
Convert-Audio 'src-44k-stereo.wav' 'mp3-44k-stereo.mp3' (Set-Format ($MEP::CreateMp3($Q::High)) 44100 2 192000)
Convert-Audio 'src-48k-mono.wav' 'flac-48k-mono.flac' (Set-Format ($MEP::CreateFlac($Q::High)) 48000 1 0)
