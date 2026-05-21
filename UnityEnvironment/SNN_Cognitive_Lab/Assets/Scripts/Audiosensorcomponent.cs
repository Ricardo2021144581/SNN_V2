using UnityEngine;
using Unity.MLAgents.Sensors;

/// <summary>
/// Captures raw audio samples from Unity's audio pipeline each audio frame
/// and exposes them as a vector observation for the SNN agent.
///
/// SETUP:
///   Add this component to the same GameObject as the AudioListener.
///   The AudioListener must be present — OnAudioFilterRead only fires
///   when audio is flowing through a GameObject that has one.
///
/// HOW IT WORKS:
///   Unity calls OnAudioFilterRead() on every MonoBehaviour attached to
///   a GameObject with an AudioListener, passing the current audio buffer.
///   We accumulate those samples into a fixed-size ring buffer.
///   SNNAgent.CollectObservations() then reads the latest snapshot.
///
/// OUTPUT:
///   A float array of length SampleWindowSize (default 1024).
///   Values are in range -1..1 (raw PCM amplitude).
///   Python's AudioEncoder.encode() receives this and converts it to
///   40 mel frequency bins before passing it to the SNN.
/// </summary>
[RequireComponent(typeof(AudioListener))]
public class AudioSensorComponent : MonoBehaviour
{
    [Tooltip("Number of samples to send to Python each observation step. " +
             "Must match AudioEncoder.audio_window in TrainingManager.py (default 1024).")]
    public int SampleWindowSize = 1024;

    // Initialised inline rather than in Awake() because Unity can call
    // OnAudioFilterRead before Awake() runs, causing a NullReferenceException.
    private float[] _ringBuffer = new float[2048]; // default SampleWindowSize * 2
    private float[] _snapshot = new float[1024]; // default SampleWindowSize
    private int _writeHead = 0;
    private object _lock = new object();

    void Awake()
    {
        // Reinitialise with correct sizes if SampleWindowSize was changed in Inspector
        if (_ringBuffer.Length != SampleWindowSize * 2)
        {
            lock (_lock)
            {
                _ringBuffer = new float[SampleWindowSize * 2];
                _snapshot = new float[SampleWindowSize];
                _writeHead = 0;
            }
        }
    }

    /// <summary>
    /// Unity audio thread callback. Fires every audio frame (~46 times/sec at 48kHz).
    /// data layout: [L0, R0, L1, R1, ...] interleaved by channel count.
    /// We mix down to mono and write into the ring buffer.
    /// </summary>
    void OnAudioFilterRead(float[] data, int channels)
    {
        lock (_lock)
        {
            int bufLen = _ringBuffer.Length;
            int sampleCount = data.Length / channels;
            for (int s = 0; s < sampleCount; s++)
            {
                // Mix all channels to mono
                float mono = 0f;
                for (int c = 0; c < channels; c++)
                    mono += data[s * channels + c];
                mono /= channels;

                _ringBuffer[_writeHead % bufLen] = mono;
                _writeHead++;
            }
        }
    }

    /// <summary>
    /// Called by SNNAgent.CollectObservations() each decision step.
    /// Copies the most recent SampleWindowSize samples into the snapshot
    /// and returns it as a flat float array safe to read on the main thread.
    /// </summary>
    public float[] GetSnapshot()
    {
        lock (_lock)
        {
            int total = _ringBuffer.Length;
            int startIdx = (_writeHead - SampleWindowSize + total * 2) % total;

            for (int i = 0; i < SampleWindowSize; i++)
                _snapshot[i] = _ringBuffer[(startIdx + i) % total];
        }
        return _snapshot;
    }
}