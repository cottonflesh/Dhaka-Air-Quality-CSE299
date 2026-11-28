/* Station map for the historical dashboard.
 * Locations: DoE Ambient Air Quality in Bangladesh, Table 1 (CAMS 1–3).
 * No live monitoring, official AQI, or unsupported geocoding is shown here.
 */
(function () {
  'use strict';

  const SITES = {
    BARC: {lat: 23.760883, lon: 90.389319, label: 'BARC · Farmgate'},
    Darussalam: {lat: 23.782167, lon: 90.355783, label: 'Darussalam · Mirpur'},
    DoE: {lat: 23.777444, lon: 90.372617, label: 'DoE · Agargaon'}
  };
  const COLORS = {BARC: '#22d3ee', Darussalam: '#a78bfa', DoE: '#fbbf24'};
  const mapElement = document.getElementById('stationMap');
  const listElement = document.getElementById('stationMapList');
  const noteElement = document.getElementById('stationMapNote');
  let map = null;
  let layer = null;
  let selectStation = null;

  const number = (v, digits = 1) => v == null || !Number.isFinite(Number(v))
    ? '—' : Number(v).toLocaleString('en-US', {maximumFractionDigits: digits});

  function createMap() {
    if (map || !mapElement || typeof L === 'undefined') return;
    map = L.map(mapElement, {scrollWheelZoom: false, zoomControl: true});
    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 19,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener noreferrer">OpenStreetMap</a> contributors'
    }).addTo(map);
    layer = L.layerGroup().addTo(map);
    map.setView([23.773, 90.372], 12);
  }

  function update({stations = [], stationRows = [], selected = 'All', start = '', end = '', onSelect = null} = {}) {
    selectStation = onSelect;
    if (!mapElement || !listElement || !noteElement) return;
    createMap();
    const names = stations.filter(name => Object.prototype.hasOwnProperty.call(SITES, name));
    const metrics = new Map(stationRows.map(row => [row.station, row]));
    listElement.replaceChildren();
    if (layer) layer.clearLayers();
    const bounds = [];

    names.forEach(name => {
      const site = SITES[name];
      const row = metrics.get(name);
      const isSelected = selected === name;
      const mean = row && row.pm25_mean != null ? `${number(row.pm25_mean)} µg/m³` : 'No measured PM2.5';
      const coverage = row ? `${number(row.pm25_coverage_pct)}%` : '—';
      const observations = row ? number(row.pm25_observed, 0) : '0';
      const color = COLORS[name];

      if (layer) {
        const marker = L.circleMarker([site.lat, site.lon], {
          radius: isSelected ? 12 : 9,
          color: '#f8fafc', weight: isSelected ? 3 : 1.5,
          fillColor: color, fillOpacity: row && row.pm25_mean != null ? 0.95 : 0.5
        }).addTo(layer);
        // Names and numeric values are from a fixed list or API numeric fields.
        marker.bindPopup(`<strong>${site.label}</strong><br>Mean PM2.5: ${mean}<br>Coverage: ${coverage}<br>Valid readings: ${observations}<br><small>Selected historical date range</small>`);
        marker.bindTooltip(site.label);
        marker.on('click', () => { if (typeof selectStation === 'function') selectStation(name); });
        bounds.push([site.lat, site.lon]);
      }

      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'station-map-row' + (isSelected ? ' station-map-row-active' : '');
      button.title = `Filter dashboard by ${name}`;
      button.setAttribute('aria-label', `Show ${site.label} in the dashboard`);
      const dot = document.createElement('span');
      dot.className = 'station-map-dot';
      dot.style.backgroundColor = color;
      const label = document.createElement('span');
      label.className = 'station-map-label';
      const nameText = document.createElement('strong');
      nameText.textContent = name;
      const subtext = document.createElement('small');
      subtext.textContent = `${mean} mean · ${coverage} coverage`;
      label.append(nameText, subtext);
      button.append(dot, label);
      button.addEventListener('click', () => {
        if (map && layer) {
          layer.eachLayer(marker => {
            const center = marker.getLatLng();
            if (Math.abs(center.lat - site.lat) < 0.00001 && Math.abs(center.lng - site.lon) < 0.00001) {
              marker.openPopup();
            }
          });
        }
        if (typeof selectStation === 'function') selectStation(name);
      });
      listElement.append(button);
    });

    if (map && bounds.length) {
      map.fitBounds(bounds, {padding: [30, 30], maxZoom: 12});
      // Ensures Leaflet measures the card's dimensions after rendering.
      map.invalidateSize();
    }
    if (!map && mapElement) {
      mapElement.textContent = 'Map tiles need internet access. Station summaries below are still available.';
      mapElement.classList.add('station-map-unavailable');
    }
    if (!names.length) {
      listElement.textContent = 'This dataset has no stations with known map coordinates.';
    }
    const excluded = stations.filter(name => !Object.prototype.hasOwnProperty.call(SITES, name));
    noteElement.textContent = `Historical station means for ${start} to ${end}; not live AQI.` +
      (excluded.length ? ` Map locations unavailable for: ${excluded.join(', ')}.` : '') +
      ' Click a station to filter the dashboard.';
  }

  window.DhakaStationMap = {update};
})();
