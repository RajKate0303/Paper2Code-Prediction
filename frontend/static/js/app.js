// frontend/static/js/app.js

// Load Dashboard Stats
async function loadStats() {
    try {
        const response = await fetch('/api/stats');
        const data = await response.json();
        
        document.getElementById('totalStudents').textContent = data.total_students || 0;
        document.getElementById('totalPredictions').textContent = data.total_predictions || 0;
        document.getElementById('atRisk').textContent = data.at_risk || 0;
        
        // Update distribution chart
        updateChart(data.class_distribution);
        
        // Load risk list
        loadRiskStudents();
        
    } catch (error) {
        console.error('Error loading stats:', error);
    }
}

// Distribution Chart
let chart = null;

function updateChart(distribution) {
    const ctx = document.getElementById('distributionChart');
    if (!ctx) return;
    
    if (chart) {
        chart.destroy();
    }
    
    const labels = distribution.map(d => d.class || 'Unknown');
    const counts = distribution.map(d => d.count || 0);
    
    chart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Students',
                data: counts,
                backgroundColor: ['#28a745', '#17a2b8', '#ffc107', '#fd7e14', '#dc3545'],
                borderRadius: 5
            }]
        },
        options: {
            responsive: true,
            plugins: {
                legend: { display: false }
            }
        }
    });
}

// Load Risk Students
async function loadRiskStudents() {
    try {
        const response = await fetch('/api/students/risk');
        const data = await response.json();
        
        const container = document.getElementById('riskList');
        if (data.length === 0) {
            container.innerHTML = '<p class="text-success"><i class="bi bi-check-circle"></i> No at-risk students</p>';
            return;
        }
        
        container.innerHTML = data.map(s => `
            <div class="alert alert-danger">
                <strong>${s.name || s.student_id}</strong> - 
                Prediction: ${s.prediction} (${(s.confidence * 100).toFixed(2)}%)
                <br><small class="text-muted">ID: ${s.student_id}</small>
            </div>
        `).join('');
        
    } catch (error) {
        console.error('Error loading risk students:', error);
    }
}

// Quick Prediction Form
document.getElementById('quickPredictForm')?.addEventListener('submit', async function(e) {
    e.preventDefault();
    
    const data = {
        student_id: `STU${Date.now()}`,
        name: document.getElementById('studentName').value || 'Student',
        age: parseInt(document.getElementById('age').value) || 18,
        gender: document.getElementById('gender').value || 'Male',
        previous_gpa: parseFloat(document.getElementById('gpa').value) || 3.0,
        study_hours: parseFloat(document.getElementById('studyHours').value) || 5,
        attendance_rate: 90,
        sleep_hours: 7,
        motivation_level: 3,
        family_income: 'Medium',
        parent_education: 'College'
    };
    
    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data)
        });
        
        const result = await response.json();
        
        const resultDiv = document.getElementById('quickResult');
        const resultText = document.getElementById('resultText');
        const resultConfidence = document.getElementById('resultConfidence');
        const resultAlert = document.getElementById('resultAlert');
        
        resultDiv.style.display = 'block';
        resultText.textContent = `🎯 ${result.prediction}`;
        resultConfidence.textContent = `Confidence: ${(result.confidence * 100).toFixed(2)}%`;
        
        resultAlert.className = 'alert';
        if (result.prediction === 'Excellent') {
            resultAlert.classList.add('alert-success');
        } else if (result.prediction === 'Good' || result.prediction === 'Average') {
            resultAlert.classList.add('alert-info');
        } else {
            resultAlert.classList.add('alert-danger');
        }
        
        this.reset();
        loadStats();
        
    } catch (error) {
        console.error('Error:', error);
        alert('Error making prediction. Please try again.');
    }
});

// Initialize Dashboard
if (document.getElementById('distributionChart')) {
    loadStats();
    setInterval(loadStats, 60000);
}

// History Page
async function loadHistory() {
    try {
        const response = await fetch('/api/predictions/history');
        const data = await response.json();
        
        const container = document.getElementById('historyTable');
        if (!container) return;
        
        if (data.length === 0) {
            container.innerHTML = '<tr><td colspan="5" class="text-center">No predictions yet</td></tr>';
            return;
        }
        
        container.innerHTML = data.map(p => `
            <tr>
                <td>${p.student_id}</td>
                <td><span class="badge bg-${p.prediction === 'Excellent' ? 'success' : p.prediction === 'Good' ? 'info' : p.prediction === 'Average' ? 'warning' : 'danger'}">${p.prediction}</span></td>
                <td>${(p.confidence * 100).toFixed(2)}%</td>
                <td>${new Date(p.prediction_date).toLocaleDateString()}</td>
                <td>${p.model_version || 'v1.0'}</td>
            </tr>
        `).join('');
        
    } catch (error) {
        console.error('Error loading history:', error);
    }
}

// Export Function
async function exportData() {
    try {
        const response = await fetch('/api/export');
        const blob = await response.blob();
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'predictions_report.csv';
        a.click();
    } catch (error) {
        console.error('Error exporting data:', error);
        alert('Error exporting data. Please try again.');
    }
}

// Load history on history page
if (document.getElementById('historyTable')) {
    loadHistory();
}