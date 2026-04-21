// frontend/js/app.js
const API_BASE = 'http://localhost:5000/api';

let allMovies = [];
let currentMethod = 'tfidf';
let debounceTimer;

const searchInput = document.getElementById('searchInput');
const autocompleteList = document.getElementById('autocompleteList');
const searchBtn = document.getElementById('searchBtn');
const methodBtns = document.querySelectorAll('.method-btn');
const genreDropdown = document.getElementById('genreDropdown');
const numRecs = document.getElementById('numRecs');
const numLabel = document.getElementById('numLabel');
const resultsGrid = document.getElementById('resultsGrid');
const loader = document.getElementById('loader');
const evalPanel = document.getElementById('evalPanel');
const errorToast = document.getElementById('errorToast');

async function init() {
    try {
        const [moviesRes, genresRes] = await Promise.all([
            fetch(`${API_BASE}/movies`),
            fetch(`${API_BASE}/genres`)
        ]);
        
        const moviesData = await moviesRes.json();
        allMovies = moviesData.movies;
        
        const genresData = await genresRes.json();
        genresData.genres.forEach(g => {
            const opt = document.createElement('option');
            opt.value = g;
            opt.textContent = g;
            genreDropdown.appendChild(opt);
        });
    } catch (err) {
        showError('Warning: Could not connect to the Backend API. Ensure Flask is running on localhost:5000.');
    }
}

numRecs.addEventListener('input', (e) => numLabel.textContent = e.target.value);

methodBtns.forEach(btn => {
    btn.addEventListener('click', (e) => {
        methodBtns.forEach(b => b.classList.remove('active'));
        e.target.classList.add('active');
        currentMethod = e.target.dataset.method;
        
        if (currentMethod === 'genre') {
            document.querySelector('.input-wrapper').classList.add('hidden');
            genreDropdown.classList.remove('hidden');
        } else {
            document.querySelector('.input-wrapper').classList.remove('hidden');
            genreDropdown.classList.add('hidden');
        }
    });
});

searchInput.addEventListener('input', (e) => {
    clearTimeout(debounceTimer);
    const val = e.target.value.trim().toLowerCase();
    autocompleteList.innerHTML = '';
    
    if (!val) return;
    
    debounceTimer = setTimeout(() => {
        const matches = allMovies.filter(m => m.toLowerCase().includes(val)).slice(0, 10);
        matches.forEach(match => {
            const li = document.createElement('li');
            li.textContent = match;
            li.addEventListener('click', () => {
                searchInput.value = match;
                autocompleteList.innerHTML = '';
            });
            autocompleteList.appendChild(li);
        });
    }, 200);
});

document.addEventListener('click', (e) => {
    if (!e.target.closest('.input-wrapper')) {
        autocompleteList.innerHTML = '';
    }
});

searchBtn.addEventListener('click', getRecommendations);
searchInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') {
        autocompleteList.innerHTML = '';
        getRecommendations();
    }
});

async function getRecommendations() {
    const top_n = parseInt(numRecs.value);
    resultsGrid.innerHTML = '';
    evalPanel.classList.add('hidden');
    
    let url = `${API_BASE}/recommend`;
    let body = {};
    let title = '';

    if (currentMethod === 'genre') {
        const genre = genreDropdown.value;
        if (!genre) return showError('Please select a genre.');
        url = `${API_BASE}/recommend/genre`;
        body = { genre, top_n };
    } else {
        title = searchInput.value.trim();
        if (!title) return showError('Please enter a movie title.');
        body = { title, method: currentMethod, top_n };
    }

    loader.classList.remove('hidden');

    try {
        const res = await fetch(url, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body)
        });

        const data = await res.json();
        
        if (!res.ok) throw new Error(data.error || 'Server error');

        renderResults(data.recommendations);
        
        if (currentMethod !== 'genre' && title) {
            fetchEvaluations(title);
        }

    } catch (err) {
        showError(err.message);
    } finally {
        loader.classList.add('hidden');
    }
}

function renderResults(recs) {
    if (recs.length === 0) {
        resultsGrid.innerHTML = '<div style="grid-column: 1/-1; text-align: center; color: #888;">No results found.</div>';
        return;
    }

    recs.forEach((rec, idx) => {
        const isGenreMethod = currentMethod === 'genre';
        const scoreVal = isGenreMethod ? rec.weighted_score : (rec.similarity_score * 100);
        const scoreLabel = isGenreMethod ? `Weighted Score: ${scoreVal.toFixed(2)}` : `Similarity: ${scoreVal.toFixed(1)}%`;
        const percentage = isGenreMethod ? (scoreVal / 10) * 100 : scoreVal;

        let genresHtml = '';
        if (Array.isArray(rec.genres)) {
            genresHtml = rec.genres.map(g => `<span class="genre-pill">${g}</span>`).join('');
        } else if (typeof rec.genres === 'string') {
            genresHtml = `<span class="genre-pill">${rec.genres}</span>`;
        }

        const card = document.createElement('div');
        card.className = 'card';
        card.style.animationDelay = `${idx * 0.05}s`;
        
        // Simple star rating display
        const rating = rec.vote_average || 0;
        const maxStars = 5;
        const starsFull = Math.round(rating / 2);
        const starStr = '★'.repeat(starsFull) + '☆'.repeat(maxStars - starsFull);

        card.innerHTML = `
            <div class="card-rank">${rec.rank}</div>
            <div class="card-title">${rec.title}</div>
            <div class="genres">${genresHtml}</div>
            <div class="rating">${starStr} <span style="font-size: 0.8rem; color: #888;">(${rating.toFixed(1)}) / ${rec.vote_count} votes</span></div>
            <div class="score-label">${scoreLabel}</div>
            <div class="progress-container">
                <div class="progress-bar" style="width: 0%"></div>
            </div>
        `;
        
        resultsGrid.appendChild(card);
        
        setTimeout(() => {
            const bar = card.querySelector('.progress-bar');
            if(bar) bar.style.width = `${Math.min(percentage, 100)}%`;
        }, 150);
    });
}

async function fetchEvaluations(title) {
    try {
        const res = await fetch(`${API_BASE}/evaluate/${encodeURIComponent(title)}`);
        if (!res.ok) return;
        const stats = await res.json();
        
        if (!stats.error) {
            document.getElementById('statIls').textContent = stats.intra_list_similarity.toFixed(3);
            document.getElementById('statOverlap').textContent = `${(stats.genre_overlap_score * 100).toFixed(0)}%`;
            document.getElementById('statBias').textContent = `${stats.popularity_bias.toFixed(2)}x`;
            evalPanel.classList.remove('hidden');
        }
    } catch (e) {
        console.error('Eval fetch failed', e);
    }
}

function showError(msg) {
    errorToast.textContent = msg;
    errorToast.classList.remove('hidden');
    errorToast.classList.add('show');
    setTimeout(() => {
        errorToast.classList.remove('show');
        setTimeout(() => errorToast.classList.add('hidden'), 300);
    }, 4000);
}

init();
