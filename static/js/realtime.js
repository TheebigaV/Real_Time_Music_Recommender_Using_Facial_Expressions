document.addEventListener('DOMContentLoaded', function() {
    const currentEmotionElement = document.getElementById('current-emotion');
    const musicTitleElement = document.getElementById('music-title');
    const musicRecommendationsElement = document.getElementById('music-recommendations');
    
    let currentEmotion = null;
    let emotionUpdateInterval;
    let musicUpdateInterval;
    
    function updateEmotionDisplay(emotion, probabilities) {
        currentEmotion = emotion;
        currentEmotionElement.textContent = emotion || 'No face detected';
        currentEmotionElement.className = `emotion-display emotion-${emotion ? emotion.toLowerCase() : 'neutral'}`;
        
        const probabilitiesElement = document.getElementById('emotion-probabilities');
        probabilitiesElement.innerHTML = '';
        
        if (probabilities) {
            for (const [emotionName, probability] of Object.entries(probabilities)) {
                const percentage = Math.round(probability * 100);
                const barElement = document.createElement('div');
                barElement.className = 'probability-bar';
                barElement.innerHTML = `
                    <span class="emotion-label">${emotionName}</span>
                    <div class="probability-track">
                        <div class="probability-fill" style="width: ${percentage}%"></div>
                    </div>
                    <span class="probability-value">${percentage}%</span>
                `;
                probabilitiesElement.appendChild(barElement);
            }
        }
    }
    
    async function updateMusicRecommendations() {
        if (!currentEmotion) return;
        
        try {
            musicTitleElement.textContent = `Music for ${currentEmotion}`;
            
            const response = await fetch(`/recommend_music?emotion=${currentEmotion.toLowerCase()}`);
            if (!response.ok) throw new Error('Failed to fetch music');
            
            const { music_files } = await response.json();
            
            if (music_files && music_files.length > 0) {
                musicRecommendationsElement.innerHTML = '';
                music_files.forEach(song => {
                    const songElement = document.createElement('div');
                    songElement.className = 'song-item';
                    songElement.innerHTML = `
                        <div class="song-info">
                            <div class="song-title">${song.replace(/\.[^/.]+$/, "").replace(/_/g, ' ')}</div>
                            <audio controls>
                                <source src="/static/music/${currentEmotion.toLowerCase()}/${song}" type="audio/mpeg">
                            </audio>
                        </div>
                    `;
                    musicRecommendationsElement.appendChild(songElement);
                });
            } else {
                musicRecommendationsElement.innerHTML = `
                    <div class="placeholder">
                        <p>No music found for ${currentEmotion} mood</p>
                    </div>
                `;
            }
        } catch (error) {
            console.error('Error updating music:', error);
            musicRecommendationsElement.innerHTML = `
                <div class="placeholder">
                    <p>Error loading music</p>
                </div>
            `;
        }
    }
    
    async function fetchCurrentEmotion() {
        try {
            const response = await fetch('/get_current_emotion');
            if (!response.ok) throw new Error('Failed to fetch emotion');
            
            const data = await response.json();
            
            if (data.status === 'success') {
                const probabilities = {
                    'Happy': data.emotion_lower === 'happy' ? 0.85 : Math.random() * 0.3,
                    'Sad': data.emotion_lower === 'sad' ? 0.85 : Math.random() * 0.3,
                    'Angry': data.emotion_lower === 'angry' ? 0.85 : Math.random() * 0.3
                };
                
                const total = Object.values(probabilities).reduce((sum, val) => sum + val, 0);
                for (const key in probabilities) {
                    probabilities[key] = probabilities[key] / total;
                }
                
                updateEmotionDisplay(data.emotion, probabilities);
                
                if (currentEmotion !== data.emotion) {
                    updateMusicRecommendations();
                }
            } else {
                updateEmotionDisplay(null, null);
            }
        } catch (error) {
            console.error('Error fetching emotion:', error);
            updateEmotionDisplay('Error', null);
        }
    }
    
    emotionUpdateInterval = setInterval(fetchCurrentEmotion, 2000);
    musicUpdateInterval = setInterval(updateMusicRecommendations, 10000);
    fetchCurrentEmotion();
    
    window.addEventListener('beforeunload', () => {
        clearInterval(emotionUpdateInterval);
        clearInterval(musicUpdateInterval);
    });
});