"""The field map web page as an API: what is on the map, and drive-to-object (field_map_web.py).

    page = Dashboard('http://127.0.0.1:8770')
    page.state()          # /state.json: objects, robot, goal_status, ...
    page.drive('bottle')  # what the page's "Drive to it" button sends; '' stops

Driving needs the stack launched with field_map_drive:=true, as for the button.
"""
import json
import urllib.error
import urllib.request


class DashboardError(RuntimeError):
    pass


class Dashboard:

    def __init__(self, url='http://127.0.0.1:8770', timeout=3.0):
        self.url = url.rstrip('/')
        self.timeout = timeout

    def _open(self, request):
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read() or b'null')
        except urllib.error.HTTPError as err:
            if err.code == 404 and request.full_url.endswith('/navigate'):
                raise DashboardError('selection unavailable: update the field map and enable driving') from err
            if err.code == 404 and request.get_method() == 'POST':
                raise DashboardError('driving is off on the field map: launch with '
                                     'field_map_drive:=true') from err
            raise DashboardError(f'field map answered HTTP {err.code}') from err
        except (urllib.error.URLError, OSError, ValueError) as err:
            raise DashboardError(f'cannot reach the field map at {self.url}: {err}') from err

    def state(self):
        return self._open(urllib.request.Request(self.url + '/state.json'))

    def drive(self, label):
        body = json.dumps({'label': label}).encode()
        return self._open(urllib.request.Request(
            self.url + '/drive', data=body, method='POST',
            headers={'Content-Type': 'application/json'}))

    def navigate(self, label, near=None):
        """Older maps must reject this, never silently fall back to a different object."""
        return self._open(urllib.request.Request(
            self.url + '/navigate', data=json.dumps({'label': label, 'near': near}).encode(),
            method='POST', headers={'Content-Type': 'application/json'}))
